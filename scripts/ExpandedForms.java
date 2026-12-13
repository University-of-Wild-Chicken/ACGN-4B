package explorer;

import edu.mit.csail.sdg.alloy4.A4Reporter;
import edu.mit.csail.sdg.ast.*;
import edu.mit.csail.sdg.parser.CompModule;
import edu.mit.csail.sdg.parser.CompUtil;
import edu.mit.csail.sdg.translator.A4Options;
import is.fivefivefive.ACGN.learn.Hyperparams;
import is.fivefivefive.ACGN.util.GlobalVariables;
import is.fivefivefive.ACGN.visitor.MASGVisitor;
import is.fivefivefive.CanDis.CanonicalAlloyPipeline;
import is.fivefivefive.CanDis.theory.AlloySemanticProfileFactory;
import kodkod.engine.satlab.SATFactory;
import org.json.JSONObject;
import parser.ast.nodes.ModelUnit;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.*;

/**
 * Prepare frozen v3.7 forms for existing typed spellings, including alpha copies
 * and identity padding. No command is executed and no equivalence is tested.
 * The virtual path, module, profile, MASG and preparation order are those of
 * EqualityVerifier. Both AST digests are returned for an independent identity check.
 */
public final class ExpandedForms {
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

    private static JSONObject extract(JSONObject req) throws Exception {
        String context = req.getString("context");
        String source = req.getString("source");
        String candidate = req.getString("candidate");
        if (context.length() > 65536 || source.length() > 8192 || candidate.length() > 8192)
            throw new IllegalArgumentException("Verifier size limit");
        CompModule bare = parse(context);
        FormulaShape left = FormulaShape.of(formula(bare, source));
        FormulaShape right = FormulaShape.of(formula(bare, candidate));

        String prefix = context + "\npred " + LEFT + " {\n" + source + "\n}\npred " + RIGHT + " ";
        String full = prefix + "{\n" + candidate + "\n}\nassert eqxAgreement { " + LEFT + "[] iff " + RIGHT
                + "[] }\ncheck eqxAgreement" + BOUNDS + "run { " + LEFT + "[] }" + BOUNDS
                + "run { not " + LEFT + "[] }" + BOUNDS;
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
            throw new IllegalArgumentException("Temporal model");
        var options = new A4Options();
        // Only identify the configured backend in the semantic profile.
        options.solver = SATFactory.DEFAULT;
        var profile = AlloySemanticProfileFactory.fromExactlyOne(module, List.of(commands.get(0)), options);
        var visitor = new MASGVisitor(new GlobalVariables(), Set.of(LEFT, RIGHT), module);
        visitor.visit(new ModelUnit(null, module), null);
        var forest = visitor.getForest();
        var lhs = CanonicalAlloyPipeline.prepare(forest.get(visitor.getForestId(LEFT)), profile);
        var rhs = CanonicalAlloyPipeline.prepare(forest.get(visitor.getForestId(RIGHT)), profile);
        return new JSONObject().put("status", "OK")
                .put("source_ast_sha256", left.digest()).put("candidate_ast_sha256", right.digest())
                .put("source_canonical", lhs.digest()).put("candidate_canonical", rhs.digest())
                .put("pipeline", CanonicalAlloyPipeline.PIPELINE_VERSION);
    }

    public static void main(String[] args) throws Exception {
        PrintStream protocol = System.out;
        System.setOut(System.err);
        try (var reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
                JSONObject req = new JSONObject(line), result;
                try {
                    result = extract(req);
                } catch (Exception | StackOverflowError e) {
                    String detail = e.getClass().getName() + ": " + e.getMessage();
                    result = new JSONObject().put("status", "PREPARATION_FAILED")
                            .put("detail", detail.substring(0, Math.min(500, detail.length())));
                }
                protocol.println(result.put("id", req.getInt("id")));
            }
        }
    }
}
