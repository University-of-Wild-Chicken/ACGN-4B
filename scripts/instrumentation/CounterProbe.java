package frontier;

import edu.mit.csail.sdg.alloy4.A4Reporter;
import edu.mit.csail.sdg.parser.CompUtil;
import edu.mit.csail.sdg.translator.A4Options;
import edu.mit.csail.sdg.translator.TranslateAlloyToKodkod;
import org.sat4j.core.VecInt;
import org.sat4j.minisat.SolverFactory;

public final class CounterProbe {
    public static void main(String[] args) throws Exception {
        if (args[0].equals("backend")) {
            var solver = SolverFactory.newDefault();
            solver.newVar(2);
            solver.addClause(new VecInt(new int[]{1, 2}));
            if (!solver.isSatisfiable()) throw new IllegalStateException();
        } else {
            var m = CompUtil.parseEverything_fromString(A4Reporter.NOP, "sig A {} run { some A } for 3");
            var answer = TranslateAlloyToKodkod.execute_command(A4Reporter.NOP, m.getAllReachableSigs(),
                m.getAllCommands().get(0), new A4Options());
            if (!answer.satisfiable()) throw new IllegalStateException();
        }
    }
}
