package explorer;

import edu.mit.csail.sdg.alloy4.A4Reporter;
import edu.mit.csail.sdg.ast.Expr;
import edu.mit.csail.sdg.ast.Sig;
import edu.mit.csail.sdg.translator.A4Options;
import edu.mit.csail.sdg.translator.A4TupleSet;
import edu.mit.csail.sdg.translator.TranslateAlloyToKodkod;
import kodkod.engine.satlab.SATFactory;
import edu.mit.csail.sdg.parser.CompModule;
import edu.mit.csail.sdg.parser.CompUtil;
import is.fivefivefive.CanDis.augmentation.StructuralAntiUnifier;
import is.fivefivefive.CanDis.theory.StructuralKey;
import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Resolved parser trees used by the native verifier and proposals from frozen CanDis. */
public final class EscapeTerms {
    private static final String PATH = Path.of(System.getProperty("java.io.tmpdir"), "escape-families.als").toString();

    private static JSONArray tree(FormulaShape shape) {
        JSONArray result = new JSONArray().put(shape.tag());
        for (FormulaShape child : shape.children()) result.put(tree(child));
        return result;
    }

    private static JSONObject formula(CompModule module, String surface) throws Exception {
        Expr expr = CompUtil.parseOneExpression_fromString(module, surface);
        if (!expr.type().is_bool || !expr.errors.isEmpty()) throw new IllegalArgumentException("Unresolved formula");
        FormulaShape shape = FormulaShape.of(expr);
        return new JSONObject().put("tree", tree(shape)).put("sha256", shape.digest());
    }

    private static StructuralKey key(JSONArray node) {
        List<StructuralKey> children = new ArrayList<>();
        for (int i = 1; i < node.length(); i++) children.add(key(node.getJSONArray(i)));
        return StructuralKey.branch(node.getString(0), children);
    }

    private static JSONArray pattern(StructuralAntiUnifier.Pattern p) {
        if (p.isHole()) return new JSONArray().put("?" + p.hole());
        String name = p.symbol();
        if (!name.startsWith("key/") || !name.endsWith("/scalars=0")) throw new IllegalArgumentException(name);
        JSONArray a = new JSONArray().put(name.substring(4, name.length() - "/scalars=0".length()));
        for (var child : p.children()) a.put(pattern(child));
        return a;
    }

    private static JSONObject propose(JSONArray rows) {
        List<StructuralAntiUnifier.Equation> eq = new ArrayList<>();
        for (int i = 0; i < rows.length(); i++) {
            var row = rows.getJSONObject(i);
            eq.add(new StructuralAntiUnifier.Equation(row.getString("id"), key(row.getJSONArray("left")), key(row.getJSONArray("right"))));
        }
        try {
            var p = StructuralAntiUnifier.propose(eq);
            for (var w : eq) if (!p.matches(w.left(), w.right())) throw new AssertionError("Uncovered witness");
            return new JSONObject().put("status", "generalized").put("left", pattern(p.left()))
                    .put("right", pattern(p.right())).put("witnesses", p.witnessIds())
                    .put("redundant", p.redundantWitnessIds()).put("holes", p.holeCount()).put("digest", p.digest());
        } catch (IllegalArgumentException e) {
            return new JSONObject().put("status", "no_schema").put("reason", e.getMessage());
        }
    }

    private static JSONObject bounded(JSONObject req) throws Exception {
        int scope = req.getInt("scope");
        int width = req.optInt("bitwidth", 4);
        int maxSeq = Math.min(scope, (1 << (width - 1)) - 1);
        String model = req.getString("context") + "\nrun {} for " + scope + " but " + width + " Int, " + maxSeq + " seq\n";
        CompModule module = CompUtil.parseEverything_fromFile(A4Reporter.NOP, new HashMap<>(Map.of(PATH, model)), PATH);
        var lhs = CompUtil.parseOneExpression_fromString(module, req.getString("source"));
        var rhs = CompUtil.parseOneExpression_fromString(module, req.getString("candidate"));
        if (!lhs.type().is_bool || !rhs.type().is_bool || !lhs.errors.isEmpty() || !rhs.errors.isEmpty())
            throw new IllegalArgumentException("Failed to resolve relaxed pair");
        var original = module.getAllCommands().get(0);
        var search = original.change(original.formula.and(lhs.iff(rhs).not()));
        var options = new A4Options();
        options.solver = SATFactory.DEFAULT;
        var instance = TranslateAlloyToKodkod.execute_command(A4Reporter.NOP, module.getAllReachableSigs(), search, options);
        var response = new JSONObject().put("scope", scope).put("bitwidth", search.bitwidth)
                .put("solver", options.solver.id()).put("mismatch", instance.satisfiable());
        if (instance.satisfiable()) {
            var assignments = new JSONObject();
            for (var sig : module.getAllReachableSigs()) {
                if (sig.builtin) continue;
                assignments.put(sig.label, tuples(instance.eval(sig)));
                for (var field : sig.getFields()) assignments.put(field.label, tuples(instance.eval(field)));
            }
            response.put("source", instance.eval(lhs)).put("candidate", instance.eval(rhs)).put("assignments", assignments);
            if (response.getBoolean("source")==response.getBoolean("candidate"))
                throw new IllegalStateException("Missing truth-value difference");
        }
        return response;
    }

    private static JSONArray tuples(A4TupleSet values) {
        var output = new JSONArray();
        for (var tuple : values) {
            var atoms = new JSONArray();
            for (int i = 0; i < tuple.arity(); i++) atoms.put(tuple.atom(i));
            output.put(atoms);
        }
        return output;
    }

    public static void main(String[] args) throws Exception {
        String last = null;
        CompModule module = null;
        try (var reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
            for (String line; (line = reader.readLine()) != null;) {
                var req = new JSONObject(line);
                JSONObject answer;
                if (req.has("scope")) {
                    answer = bounded(req);
                } else if (req.has("equations")) {
                    answer = propose(req.getJSONArray("equations"));
                } else {
                    String context = req.getString("context");
                    if (!context.equals(last)) {
                        module = CompUtil.parseEverything_fromFile(A4Reporter.NOP, new HashMap<>(Map.of(PATH, context)), PATH);
                        last = context;
                    }
                    answer = new JSONObject().put("source", formula(module, req.getString("source")))
                            .put("candidate", formula(module, req.getString("candidate")));
                }
                System.out.println(answer.put("id", req.getString("id")));
            }
        }
    }
}
