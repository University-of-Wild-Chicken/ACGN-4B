package explorer;

import edu.mit.csail.sdg.alloy4.A4Reporter;
import edu.mit.csail.sdg.alloy4.Err;
import edu.mit.csail.sdg.ast.*;
import edu.mit.csail.sdg.parser.CompModule;
import edu.mit.csail.sdg.parser.CompUtil;
import edu.mit.csail.sdg.translator.*;
import is.fivefivefive.ACGN.learn.Hyperparams;
import is.fivefivefive.ACGN.learn.Rewarder;
import is.fivefivefive.ACGN.util.GlobalVariables;
import is.fivefivefive.ACGN.util.InstancePool;
import is.fivefivefive.ACGN.visitor.MASGVisitor;
import is.fivefivefive.CanDis.CanonicalAlloyPipeline;
import is.fivefivefive.CanDis.theory.AlloySemanticProfileFactory;
import kodkod.engine.satlab.SATFactory;
import org.json.JSONObject;
import parser.ast.nodes.ModelUnit;
import parser.etc.Pair;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.*;

/** Single-process JSONL verifier. The client kills/replaces the JVM on a deadline. */
public final class EqualityVerifier {
    private static final int SCOPE = Hyperparams.SCOPE;
    private static final String LEFT = "eqxOriginal";
    private static final String RIGHT = "eqxCandidate";
    private static final String VIRTUAL = Path.of(System.getProperty("java.io.tmpdir"),
            "eqx-verification.als").toAbsolutePath().normalize().toString();
    private static final String BOUNDS = " for " + SCOPE + " but " + SCOPE + " Int, " + SCOPE + " seq\n";

    private static CompModule parse(String text) {
        return CompUtil.parseEverything_fromFile(A4Reporter.NOP, new HashMap<>(Map.of(VIRTUAL, text)), VIRTUAL);
    }

    private static Expr formula(CompModule module, String text) {
        Expr expr = CompUtil.parseOneExpression_fromString(module, text);
        if (!expr.type().is_bool || !expr.errors.isEmpty()) throw new IllegalArgumentException("Expected an Alloy formula");
        return expr;
    }

    private static Func body(CompModule module, String name) {
        for (Func f : module.getAllFunc()) if (f.label.equals("this/" + name) && f.count() == 0 && f.isPred) return f;
        throw new IllegalArgumentException("Missing verifier predicate " + name);
    }

    private static A4Solution solve(CompModule module, Command command, A4Options options) {
        return Objects.requireNonNull(TranslateAlloyToKodkod.execute_command(A4Reporter.NOP,
                module.getAllReachableSigs(), command, options), "Missing solver result");
    }

    private static JSONObject finish(JSONObject result, String status) {
        return result.put("status", status).put("reward", result.getDouble("syntax_reward")
                + result.getDouble("correctness_reward"));
    }

    private static String detail(Throwable error) {
        String message = error.getClass().getSimpleName() + ": " + error.getMessage();
        return message.substring(0, Math.min(message.length(), 500));
    }

    private static JSONObject score(JSONObject req, PrintStream protocol, boolean checkCanonical) throws Exception {
        JSONObject result = new JSONObject().put("id", req.getInt("id")).put("syntax_reward", 0.0)
                .put("correctness_reward", 0.0).put("accepted", false).put("typed", false)
                .put("rewarder_score", JSONObject.NULL).put("canonical_equal", JSONObject.NULL)
                .put("scope", SCOPE).put("bitwidth", SCOPE).put("maxseq", SCOPE);
        String context = req.getString("context");
        String source = req.getString("source");
        String candidate = req.getString("candidate");
        if (context.length() > 65536 || source.length() > 8192 || candidate.length() > 8192)
            return finish(result, "SIZE_LIMIT");
        String stage = "INVALID_SOURCE";
        try {
            CompModule bare = parse(context);
            Expr originalExpression = formula(bare, source);
            FormulaShape left = FormulaShape.of(originalExpression);
            // Grammar only: parse an exact single expression in parentheses, before name/type resolution.
            stage = "INVALID_PREDICATE";
            String prefixGrammar = "pred eqxSyntax ";
            String grammar = prefixGrammar + "{\n(" + candidate + ")\n}";
            CompModule syntax = CompUtil.parseOneModule(grammar);
            var rawFunctions = syntax.getAllFunc().makeCopy().stream()
                    .filter(f -> !f.label.equals("$$Default")).toList();
            if (rawFunctions.size() != 1) return finish(result, stage);
            int[] grammarSpan = rawFunctions.get(0).getBody().span().toStartEnd(grammar);
            if (grammarSpan == null || grammarSpan[0] != prefixGrammar.length() || grammarSpan[1] != grammar.length())
                return finish(result, stage);

            stage = "TYPE_ERROR";
            // Resolve in the unmodified vocabulary first, where verifier callables do not exist.
            Expr candidateExpression;
            try {
                candidateExpression = CompUtil.parseOneExpression_fromString(bare, candidate);
            } catch (edu.mit.csail.sdg.alloy4.ErrorType | edu.mit.csail.sdg.alloy4.ErrorSyntax invalid) {
                return finish(result.put("syntax_reward", 0.1).put("detail", detail(invalid)), stage);
            }
            if (!candidateExpression.errors.isEmpty()) return finish(result.put("syntax_reward", 0.1), stage);
            if (!candidateExpression.type().is_bool) return finish(result, "NOT_FORMULA");
            FormulaShape right = FormulaShape.of(candidateExpression);
            result.put("syntax_reward", 0.1).put("typed", true).put("source_ast_sha256", left.digest())
                    .put("candidate_ast_sha256", right.digest());
            protocol.println(new JSONObject().put("event", "typed").put("id", req.getInt("id")));
            if (left.equals(right)) return finish(result, "ALPHA_COPY");
            if (FormulaShape.noveltyKey(originalExpression).equals(FormulaShape.noveltyKey(candidateExpression)))
                return finish(result, "IDENTITY_PADDING");

            // All commands below share the same scope, integer width, max sequence, and facts.
            // Guard the exact braced body span against a proposal escaping its predicate.
            String prefix = context + "\npred " + LEFT + " {\n" + source + "\n}\npred " + RIGHT + " ";
            String full = prefix + "{\n" + candidate + "\n}\nassert eqxAgreement { " + LEFT + "[] iff " + RIGHT
                    + "[] }\ncheck eqxAgreement" + BOUNDS + "run { " + LEFT + "[] }" + BOUNDS
                    + "run { not " + LEFT + "[] }" + BOUNDS;
            stage = "MODULE_ERROR";
            CompModule module = parse(full);
            var commands = module.getAllCommands();
            if (commands.size() != 3 || !commands.get(0).check || !commands.get(0).label.equals("eqxAgreement"))
                throw new IllegalArgumentException("Expected exactly the generated commands");
            Func candidateFunction = body(module, RIGHT);
            int[] span = candidateFunction.getBody().span().toStartEnd(full);
            if (span == null || span[0] != prefix.length() || span[1] != prefix.length() + candidate.length() + 4
                    || !FormulaShape.of(candidateFunction.getBody()).equals(right)
                    || !FormulaShape.of(body(module, LEFT).getBody()).equals(left))
                throw new IllegalArgumentException("Expression escaped its predicate body");
            if (CompUtil.isTemporalModel(module.getAllReachableSigs(), commands.get(0)))
                return finish(result, "TEMPORAL_UNSUPPORTED");

            stage = "CANONICAL_ERROR";
            var options = new A4Options();
            options.solver = SATFactory.DEFAULT;
            if (checkCanonical) {
                var profile = AlloySemanticProfileFactory.fromExactlyOne(module, List.of(commands.get(0)), options);
                var visitor = new MASGVisitor(new GlobalVariables(), Set.of(LEFT, RIGHT), module);
                visitor.visit(new ModelUnit(null, module), null);
                var forest = visitor.getForest();
                var lhs = CanonicalAlloyPipeline.prepare(forest.get(visitor.getForestId(LEFT)), profile);
                var rhs = CanonicalAlloyPipeline.prepare(forest.get(visitor.getForestId(RIGHT)), profile);
                var decisions = CanonicalAlloyPipeline.compareSourceCommands(module, LEFT, RIGHT);
                if (decisions.size() != 1) throw new IllegalStateException("Missing CanDis comparison decision");
                var decision = decisions.get(0);
                result.put("canonical_equal", lhs.equivalentTo(rhs)).put("source_canonical", lhs.digest())
                        .put("candidate_canonical", rhs.digest()).put("command_rules", decision.rules())
                        .put("carrier_bounds", decision.carrierBounds()).put("pipeline", CanonicalAlloyPipeline.PIPELINE_VERSION);
            }

            stage = "SOLVER_ERROR";
            var comparison = solve(module, commands.get(0), options);
            boolean mismatch = comparison.satisfiable();
            if (mismatch && !checkCanonical) result.put("counterexample_instance", comparison.toString());
            result.put("counterexample", mismatch).put("solver", options.solver.id());
            // Real witnesses of *both* source polarities in the original facts prevent vacuity.
            var positive = solve(module, commands.get(1), options);
            var negative = solve(module, commands.get(2), options);
            result.put("positive_sat", positive.satisfiable()).put("negative_sat", negative.satisfiable());
            if (!positive.satisfiable() && !negative.satisfiable()) return finish(result, "INCONSISTENT_CONTEXT");
            if (!positive.satisfiable() || !negative.satisfiable()) return finish(result, "ONE_SIDED_SOURCE");

            stage = "REWARDER_ERROR";
            var pos = new InstancePool(2);
            var neg = new InstancePool(2);
            pos.add(positive);
            neg.add(negative);
            // Rewarder constructs fresh commands for over/undercoverage. Bind the same module
            // facts into both expressions so out-of-context assignments cannot penalize a rewrite.
            module.addGlobal("eqxFacts", module.getAllReachableFacts());
            String oracle = "(eqxFacts and " + LEFT + "[])";
            String proposal = "(eqxFacts and " + RIGHT + "[])";
            double observed = Rewarder.computeReward(module, Pair.of(pos, neg), oracle, RIGHT, proposal, 2);
            if (!Double.isFinite(observed) || observed < 0 || observed > 1)
                throw new IllegalStateException("Invalid Rewarder score " + observed);
            result.put("rewarder_score", observed);
            if (mismatch) return finish(result, "COUNTEREXAMPLE");
            if (observed != 1.0) return finish(result, "REWARDER_DISAGREES");
            result.put("correctness_reward", observed).put("accepted", true);
            return finish(result, "BOUNDED_EQUIVALENT");
        } catch (edu.mit.csail.sdg.alloy4.ErrorFatal e) {
            return finish(result.put("detail", detail(e)), "WORKER_ERROR");
        } catch (Err | IllegalArgumentException e) {
            return finish(result.put("detail", detail(e)), stage);
        } catch (RuntimeException | StackOverflowError e) {
            return finish(result.put("detail", detail(e)), stage);
        }
    }

    public static void main(String[] args) throws Exception {
        run(true);
    }

    static void run(boolean checkCanonical) throws Exception {
        PrintStream protocol = System.out;
        // Historical Java classes print diagnostics to stdout. Keep JSONL as a separate stream.
        System.setOut(System.err);
        try (var reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) protocol.println(score(new JSONObject(line), protocol, checkCanonical));
        }
    }
}
