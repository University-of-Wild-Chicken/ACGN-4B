package explorer.transfer;

import edu.mit.csail.sdg.alloy4.A4Reporter;
import edu.mit.csail.sdg.ast.Command;
import edu.mit.csail.sdg.ast.Expr;
import edu.mit.csail.sdg.parser.CompModule;
import edu.mit.csail.sdg.parser.CompUtil;
import edu.mit.csail.sdg.translator.A4Options;
import edu.mit.csail.sdg.translator.TranslateAlloyToKodkod;
import kodkod.engine.satlab.SATFactory;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.Objects;

/** Independent replay: Alloy expressions plus facts in one parser-owned command at new bounds. */
public final class TransferCheck {
    private static Expr formula(CompModule module, String text) {
        Expr expr = CompUtil.parseOneExpression_fromString(module, text);
        if (!expr.type().is_bool || !expr.errors.isEmpty()) throw new IllegalArgumentException("Expected closed formula");
        return expr;
    }

    private static boolean sat(CompModule module, Command bounds, A4Options options, Expr query) {
        // The parsed run includes the global facts. Preserve that formula and all original command bounds.
        Command command = bounds.change(bounds.formula.and(query));
        return Objects.requireNonNull(TranslateAlloyToKodkod.execute_command(A4Reporter.NOP,
                module.getAllReachableSigs(), command, options)).satisfiable();
    }

    private static JSONObject check(JSONObject input) {
        int scope = input.getInt("scope");
        if (scope != 4 && scope != 5) throw new IllegalArgumentException("Diagnostic scopes must be 4 or 5");
        String source = input.getString("context") + "\nrun {} for " + scope + " but 4 Int, " + scope + " seq\n";
        String path = Path.of(System.getProperty("java.io.tmpdir"), "eqx-transfer.als").toAbsolutePath().toString();
        var module = CompUtil.parseEverything_fromFile(A4Reporter.NOP, new HashMap<>(Map.of(path, source)), path);
        if (module.getAllCommands().size() != 1) throw new IllegalArgumentException("Context contained a command");
        var bounds = module.getAllCommands().get(0);
        var lhs = formula(module, input.getString("source"));
        var rhs = formula(module, input.getString("candidate"));
        if (lhs.hasTemporal() || rhs.hasTemporal() || CompUtil.isTemporalModel(module.getAllReachableSigs(), bounds))
            throw new IllegalArgumentException("Transfer replay requires a static input");
        var options = new A4Options();
        options.solver = SATFactory.DEFAULT;
        boolean mismatch = sat(module, bounds, options, lhs.iff(rhs).not());
        boolean positive = sat(module, bounds, options, lhs);
        boolean negative = sat(module, bounds, options, lhs.not());
        String status = mismatch ? "COUNTEREXAMPLE" : positive && negative ? "BOUNDED_EQUIVALENT"
                : positive || negative ? "ONE_SIDED_SOURCE" : "INCONSISTENT_CONTEXT";
        return new JSONObject().put("scope", scope).put("bitwidth", bounds.bitwidth).put("maxseq", bounds.maxseq)
                .put("solver", options.solver.id()).put("counterexample", mismatch).put("positive_sat", positive)
                .put("negative_sat", negative).put("status", status);
    }

    public static void main(String[] args) throws Exception {
        try (var reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
                JSONObject input = new JSONObject(line);
                JSONObject result;
                try {
                    result = check(input);
                } catch (RuntimeException | StackOverflowError error) {
                    String detail = error.toString();
                    result = new JSONObject().put("scope", input.getInt("scope")).put("bitwidth", 4)
                            .put("status", "ERROR").put("detail", detail.substring(0, Math.min(500, detail.length())));
                }
                System.out.println(result.put("id", input.get("id")));
            }
        }
    }
}
