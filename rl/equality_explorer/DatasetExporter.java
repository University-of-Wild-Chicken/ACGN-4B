import java.io.*;
import java.util.*;
import java.util.regex.*;
import java.util.stream.Collectors;

import edu.mit.csail.sdg.alloy4.A4Reporter;
import edu.mit.csail.sdg.ast.*;
import edu.mit.csail.sdg.parser.CompModule;
import edu.mit.csail.sdg.parser.CompUtil;
import edu.mit.csail.sdg.translator.*;
import org.json.*;

/** Extract closed Boolean occurrences using the resolved Alloy AST and declaration identities. */
public final class DatasetExporter {
    private final IdentityHashMap<Expr, String> globals = new IdentityHashMap<>();
    private final Map<String,String> spellings = new HashMap<>();
    private final CompModule original, masked;
    private final String context;
    private static final Pattern NAME = Pattern.compile("[A-Za-z_$][A-Za-z_$0-9]*");

    DatasetExporter(String schema) throws Exception {
        original = CompUtil.parseEverything_fromString(A4Reporter.NOP, schema);
        int sigs=0, fields=0;
        for (Sig sig : original.getAllSigs()) {
            if (sig.isVariable != null || !sig.getFacts().isEmpty()) throw new IllegalArgumentException("nonstatic schema or signature fact");
            bind(sig, sig.label.replaceFirst("^this/", ""), "S" + sigs++);
            for (Sig.Field field : sig.getFields()) {
                if (field.isVariable != null) throw new IllegalArgumentException("temporal field");
                bind(field, field.label, "F" + fields++);
            }
        }
        if (sigs > 128 || fields > 128 || !original.getAllFacts().isEmpty()) throw new IllegalArgumentException("unsupported schema");
        context = NAME.matcher(schema).replaceAll(m -> spellings.getOrDefault(m.group(), m.group()));
        masked = CompUtil.parseEverything_fromString(A4Reporter.NOP, context);
    }

    private void bind(Expr obj, String name, String mask) {
        if (spellings.putIfAbsent(name,mask) != null) throw new IllegalArgumentException("overloaded name");
        globals.put(obj,mask);
    }

    private record Binding(Expr variable, String domain) {}
    private final Map<String,CompModule> boundContexts = new HashMap<>();

    private final class Printer {
        private Printer() {}
        private Printer(List<Binding> free) {
            for (Binding b : free) bindLocal(b.variable());
        }
        private final IdentityHashMap<Expr,String> locals = new IdentityHashMap<>();
        private int index;
        private String bindLocal(Expr name) {
            if (index >= 256) throw new IllegalArgumentException("variable capacity");
            String id = "V" + index++;
            locals.put(name,id);
            return id;
        }
        private String declarations(ExprQt q) {
            List<String> decls = new ArrayList<>();
            for (Decl d : q.decls) {
                Expr bound = d.expr.deNOP();
                String domain = bound instanceof ExprUnary u && u.op == ExprUnary.Op.ONEOF ? show(u.sub) : show(bound);
                String names = d.names.stream().map(this::bindLocal).collect(Collectors.joining(", "));
                decls.add((d.disjoint != null ? "disj " : "") + names + " : " + domain);
            }
            return String.join(", ",decls);
        }
        private String show(Expr e) {
            if (globals.containsKey(e)) return globals.get(e);
            if (e instanceof Sig && ((Sig)e).builtin) return ((Sig)e).label;
            if (e instanceof ExprVar) {
                if (!locals.containsKey(e)) throw new IllegalArgumentException("open subtree");
                return locals.get(e);
            }
            if (e instanceof ExprConstant) {
                ExprConstant c = (ExprConstant)e;
                return switch (c.op) {
                    case IDEN -> "iden";
                    case EMPTYNESS -> "none";
                    case NUMBER -> Integer.toString(c.num);
                    default -> throw new IllegalArgumentException("unsupported constant " + c.op);
                };
            }
            if (e instanceof ExprUnary u) {
                String arg = show(u.sub);
                return switch (u.op) {
                    case NOOP -> arg;
                    case ONEOF -> "one " + arg;
                    case SOMEOF -> "some " + arg;
                    case SETOF -> "set " + arg;
                    case LONEOF -> "lone " + arg;
                    case NO, SOME, ONE, LONE, NOT, TRANSPOSE, CARDINALITY, CLOSURE, RCLOSURE -> "(" + u.op + " " + arg + ")";
                    default -> throw new IllegalArgumentException("unsupported unary " + u.op);
                };
            }
            if (e instanceof ExprBinary b) return "(" + show(b.left) + " " + b.op + " " + show(b.right) + ")";
            if (e instanceof ExprQt q) {
                String d=declarations(q), body=show(q.sub);
                if (q.op == ExprQt.Op.COMPREHENSION) return "{ " + d + " | " + body + " }";
                return "(" + q.op + " " + d + " | " + body + ")";
            }
            if (e instanceof ExprList l && (l.op==ExprList.Op.AND || l.op==ExprList.Op.OR)) {
                String op = l.op==ExprList.Op.AND ? " and " : " or ";
                return "(" + l.args.stream().map(this::show).collect(Collectors.joining(op)) + ")";
            }
            if (e instanceof ExprLet l) {
                String value = show(l.expr);
                return "(let " + bindLocal(l.var) + " = " + value + " | " + show(l.sub) + ")";
            }
            throw new IllegalArgumentException("unsupported " + e.getClass().getSimpleName());
        }
        private String alternative(Expr e) {
            if (e instanceof ExprUnary u) {
                if (u.op == ExprUnary.Op.SOME) return "(not (no " + show(u.sub) + "))";
                if (u.op == ExprUnary.Op.NO) return "(not (some " + show(u.sub) + "))";
                if (u.op == ExprUnary.Op.ONE) {
                    String arg=show(u.sub);
                    return "((some " + arg + ") and (lone " + arg + "))";
                }
            }
            if (e instanceof ExprQt q && (q.op==ExprQt.Op.ALL || q.op==ExprQt.Op.NO)) {
                String d=declarations(q), body=show(q.sub);
                return q.op==ExprQt.Op.ALL ? "(no " + d + " | (not " + body + "))" : "(not (some " + d + " | " + body + "))";
            }
            if (e instanceof ExprBinary b) {
                String l=show(b.left), r=show(b.right);
                return switch (b.op) {
                    case IN -> "(no (" + l + " - " + r + "))";
                    case NOT_IN -> "(some (" + l + " - " + r + "))";
                    case IMPLIES -> "((not " + l + ") or " + r + ")";
                    case EQUALS, NOT_EQUALS, IFF -> "(" + r + " " + b.op + " " + l + ")";
                    default -> null;
                };
            }
            if (e instanceof ExprList l && (l.op == ExprList.Op.AND || l.op == ExprList.Op.OR) && l.args.size() >= 2) {
                String dual = l.op == ExprList.Op.AND ? " or " : " and ";
                return "(not (" + l.args.stream().map(a -> "(not " + show(a) + ")").collect(Collectors.joining(dual)) + "))";
            }
            return null;
        }
    }
    private Expr parseMasked(String body) throws Exception {
        Expr e=CompUtil.parseOneExpression_fromString(masked, body);
        if (!e.type().is_bool) throw new IllegalArgumentException("expected formula");
        return e;
    }
    private boolean satisfiable(Expr f) throws Exception {
        Command c = new Command(false, 3, 4, 3, null, masked.getAllReachableFacts().and(f));
        return TranslateAlloyToKodkod.execute_command(A4Reporter.NOP, masked.getAllReachableSigs(), c, new A4Options()).satisfiable();
    }

    private void occurrences(Expr e, String path, List<Binding> scope, JSONArray rows, JSONObject skips) {
        e = e.deNOP();
        if (e.type().is_bool) {
            try {
                ArrayList<Binding> free = new ArrayList<>();
                for (Binding b : scope) if (e.hasVar((ExprVar)b.variable())) free.add(b);
                String src = new Printer(free).show(e), alt = new Printer(free).alternative(e);
                if (alt != null && !alt.equals(src)) {
                    StringBuilder active = new StringBuilder(context);
                    JSONArray bindings = new JSONArray();
                    for (int i=0; i<free.size(); i++) {
                        String slot="V" + i, domain=free.get(i).domain();
                        active.append("\none sig ").append(slot).append(" in ").append(domain).append(" {}");
                        bindings.put(new JSONObject().put("slot",slot).put("domain",domain));
                    }
                    String env=active.toString();
                    CompModule m=masked;
                    if (!free.isEmpty()) {
                        if (!boundContexts.containsKey(env)) boundContexts.put(env,CompUtil.parseEverything_fromString(A4Reporter.NOP,env));
                        m=boundContexts.get(env);
                    }
                    if (!CompUtil.parseOneExpression_fromString(m,src).type().is_bool ||
                        !CompUtil.parseOneExpression_fromString(m,alt).type().is_bool) throw new IllegalArgumentException("nonformula");
                    rows.put(new JSONObject().put("source",src).put("target",alt).put("subtree",path)
                             .put("context",env).put("bindings",bindings));
                }
            } catch (Exception ex) {
                skips.increment(ex.getMessage()!=null && ex.getMessage().equals("open subtree") ? "openOccurrence" : "unsupportedOccurrence");
            }
        }
        List<Expr> children = new ArrayList<>();
        if (e instanceof ExprUnary u) children.add(u.sub);
        if (e instanceof ExprBinary b) { children.add(b.left); children.add(b.right); }
        if (e instanceof ExprQt q) {
            List<Binding> next = new ArrayList<>(scope);
            int i=0;
            for (Decl d:q.decls) {
                occurrences(d.expr,path+"."+i++,next,rows,skips);
                Expr bound=d.expr.deNOP();
                if (bound instanceof ExprUnary u && u.op==ExprUnary.Op.ONEOF && d.disjoint==null && d.disjoint2==null) {
                    String domain=globals.get(u.sub.deNOP());
                    if (domain!=null && u.sub.deNOP() instanceof Sig) {
                        for (Expr name:d.names) next.add(new Binding(name,domain));
                    }
                }
            }
            occurrences(q.sub,path+"."+i,next,rows,skips);
            return;
        }
        if (e instanceof ExprLet l) { children.add(l.expr); children.add(l.sub); }
        if (e instanceof ExprList l) children.addAll(l.args);
        for (int i=0; i<children.size(); i++) occurrences(children.get(i),path + "." + i,scope,rows,skips);
    }

    public static void main(String[] args) throws Exception {
        BufferedReader in=new BufferedReader(new InputStreamReader(System.in, java.nio.charset.StandardCharsets.UTF_8));
        Map<String,DatasetExporter> schemas=new HashMap<>();
        for (String line; (line=in.readLine()) != null;) {
            JSONObject result=new JSONObject();
            try {
                JSONObject req=new JSONObject(line);
                String schema=req.getString("context");
                if (!schemas.containsKey(schema)) schemas.put(schema,new DatasetExporter(schema));
                DatasetExporter ex=schemas.get(schema);
                result.put("context",ex.context);
                if (req.has("checkPair")) {
                    Expr a=ex.parseMasked(req.getString("source")), b=ex.parseMasked(req.getString("target"));
                    result.put("passed",ex.satisfiable(ExprConstant.TRUE) && !ex.satisfiable(a.iff(b).not()));
                } else {
                    Expr expr = CompUtil.parseOneExpression_fromString(ex.original,"{\n" + req.getString("body") + "\n}").deNOP();
                    JSONArray rows=new JSONArray(); JSONObject skips=new JSONObject();
                    ex.occurrences(expr,"root",List.of(),rows,skips);
                    result.put("rows",rows).put("skips",skips);
                    try {
                        String root=ex.new Printer().show(expr);
                        ex.parseMasked(root); result.put("root",root);
                    } catch (Exception unsupported) { result.put("unsupportedRoot",true); }
                }
            } catch (Exception ex) { result.put("error",ex.toString()); }
            System.out.println(result);
        }
    }
}
