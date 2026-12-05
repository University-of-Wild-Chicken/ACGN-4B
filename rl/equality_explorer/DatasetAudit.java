import java.io.*;
import java.util.*;

import edu.mit.csail.sdg.alloy4.A4Reporter;
import edu.mit.csail.sdg.ast.*;
import edu.mit.csail.sdg.parser.CompModule;
import edu.mit.csail.sdg.parser.CompUtil;
import edu.mit.csail.sdg.translator.*;
import org.json.JSONObject;

/** Reparse final serialized examples and independently challenge every SFT label. */
public final class DatasetAudit {
    private static final class Scope {
        final CompModule module;
        final Expr facts;
        final boolean inhabited;
        Scope(String context) throws Exception {
            module=CompUtil.parseEverything_fromString(A4Reporter.NOP,context);
            facts=module.getAllReachableFacts();
            inhabited=satisfiable(facts);
        }
        boolean satisfiable(Expr formula) throws Exception {
            Command cmd=new Command(false,3,4,3,null,formula);
            return TranslateAlloyToKodkod.execute_command(A4Reporter.NOP,module.getAllReachableSigs(),cmd,new A4Options()).satisfiable();
        }
        String challenge(String source, String target) throws Exception {
            if (!inhabited) return "empty_context";
            Expr a=CompUtil.parseOneExpression_fromString(module,source);
            Expr b=CompUtil.parseOneExpression_fromString(module,target);
            if (!a.type().is_bool || !b.type().is_bool) return "nonformula";
            return satisfiable(facts.and(a.iff(b).not())) ? "counterexample" : "bounded_equal";
        }
    }
    public static void main(String[] args) throws Exception {
        Map<String, Scope> scopes=new LinkedHashMap<>(128,0.75f,true) {
            protected boolean removeEldestEntry(Map.Entry<String, Scope> entry) { return size()>64; }
        };
        BufferedReader in=new BufferedReader(new InputStreamReader(System.in,java.nio.charset.StandardCharsets.UTF_8));
        int fail=0;
        for (String line; (line=in.readLine())!=null;) {
            JSONObject row=new JSONObject(line), answer=new JSONObject().put("id",row.getString("id"));
            try {
                String context=row.getString("context");
                if (!scopes.containsKey(context)) scopes.put(context,new Scope(context));
                answer.put("status",scopes.get(context).challenge(row.getString("source"),row.getString("target")));
            } catch (Exception e) { answer.put("status","error").put("detail",e.toString()); }
            if (!answer.getString("status").equals("bounded_equal")) fail++;
            System.out.println(answer);
        }
        if (fail!=0) System.exit(1);
    }
}
