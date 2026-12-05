package explorer;

import edu.mit.csail.sdg.alloy4.A4Reporter;
import edu.mit.csail.sdg.ast.*;
import edu.mit.csail.sdg.parser.CompModule;
import edu.mit.csail.sdg.parser.CompUtil;
import org.json.JSONObject;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.*;

/** Independent reparsing for contextual alpha identity and a limited padding sensitivity. */
public final class DiscoveryShape {
    private static final String VIRTUAL = Path.of(System.getProperty("java.io.tmpdir"),
            "eqx-discovery-shape.als").toAbsolutePath().toString();

    private static CompModule parse(String context) {
        return CompUtil.parseEverything_fromFile(A4Reporter.NOP, new HashMap<>(Map.of(VIRTUAL, context)), VIRTUAL);
    }
    private static Expr resolve(CompModule module, String formula) {
        var expr = CompUtil.parseOneExpression_fromString(module, formula);
        if (!expr.type().is_bool || !expr.errors.isEmpty()) throw new IllegalArgumentException("Expected resolved formula");
        return expr;
    }
    private static boolean containsProper(FormulaShape parent, FormulaShape target) {
        return parent.children().stream().anyMatch(c -> c.equals(target) || containsProper(c, target));
    }
    private static FormulaShape normalizeNegatedMultiplicity(FormulaShape shape) {
        var children = shape.children().stream().map(DiscoveryShape::normalizeNegatedMultiplicity).toList();
        if (shape.tag().equals("NOT") && children.size()==1) {
            var child = children.get(0);
            if (child.tag().equals("SOME")) return new FormulaShape("NO", child.children());
            if (child.tag().equals("NO")) return new FormulaShape("SOME", child.children());
        }
        return new FormulaShape(shape.tag(), children);
    }
    private static FormulaShape paddingKey(Expr expr) {
        return normalizeNegatedMultiplicity(FormulaShape.noveltyKey(expr));
    }
    /** Candidate collapses to the input by deleting a single top-level conjunct/disjunct,
        retaining any leading negation. This is only a sensitivity on already SAT-verified pairs. */
    private static boolean topLevelExtension(FormulaShape source, Expr candidate) {
        Expr e = candidate.deNOP();
        boolean negated = false;
        while (e instanceof ExprUnary u && u.op == ExprUnary.Op.NOT) {
            negated = !negated;
            e = u.sub.deNOP();
        }
        List<Expr> args;
        boolean and;
        if (e instanceof ExprList l && (l.op == ExprList.Op.AND || l.op == ExprList.Op.OR)) {
            and = l.op == ExprList.Op.AND;
            args = l.args;
        } else if (e instanceof ExprBinary b && (b.op == ExprBinary.Op.AND || b.op == ExprBinary.Op.OR)) {
            and = b.op == ExprBinary.Op.AND;
            args = List.of(b.left, b.right);
        } else return false;
        for (int omit = 0; args.size()>1 && omit < args.size(); omit++) {
            Expr kept = null;
            for (int i = 0; i < args.size(); i++) {
                if (i != omit) kept = kept == null ? args.get(i) : and ? kept.and(args.get(i)) : kept.or(args.get(i));
            }
            if (paddingKey(negated ? kept.not() : kept).equals(source)) return true;
        }
        return false;
    }
    private static JSONObject inspect(JSONObject input) throws Exception {
        var raw = parse(input.getString("context"));
        var source = resolve(raw, input.getString("source"));
        var candidate = resolve(raw, input.getString("candidate"));
        var normalizedContext = parse(input.getString("alpha_context"));
        var left = resolve(normalizedContext, input.getString("alpha_source"));
        var right = resolve(normalizedContext, input.getString("alpha_candidate"));
        return new JSONObject().put("id", input.getString("id"))
                .put("source_ast_sha256", FormulaShape.of(source).digest())
                .put("candidate_ast_sha256", FormulaShape.of(candidate).digest())
                .put("alpha_source_ast", FormulaShape.of(left).digest())
                .put("alpha_candidate_ast", FormulaShape.of(right).digest())
                .put("source_embedded_in_candidate", containsProper(paddingKey(candidate),paddingKey(source)))
                .put("top_level_identity_extension", topLevelExtension(paddingKey(source),candidate));
    }
    public static void main(String[] args) throws Exception {
        try (var input = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
            String line;
            while ((line = input.readLine()) != null) System.out.println(inspect(new JSONObject(line)));
        }
    }
}
