package explorer;

import edu.mit.csail.sdg.alloy4.A4Reporter;
import edu.mit.csail.sdg.ast.*;
import edu.mit.csail.sdg.parser.CompModule;
import edu.mit.csail.sdg.parser.CompUtil;
import edu.mit.csail.sdg.translator.A4Options;
import edu.mit.csail.sdg.translator.TranslateAlloyToKodkod;
import kodkod.engine.satlab.SATFactory;
import org.json.JSONObject;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.*;
import java.util.function.UnaryOperator;

/** A deterministic bounded key for novelty filtering. The base verifier still uses the original AST. */
public final class RewriteNormalizer {
    private static final String FILE = Path.of(System.getProperty("java.io.tmpdir"), "eqx-novelty.als").toString();
    private final CompModule module;
    private final A4Options options = new A4Options();
    private final List<UnaryOperator<Expr>> scopes = new ArrayList<>();
    private final Map<String, Boolean> unsatCache = new HashMap<>();
    private final Set<String> unresolved = new LinkedHashSet<>();
    private int calls, removed, carriers;

    private RewriteNormalizer(String context) {
        var text = new StringBuilder(context);
        for (int bound : List.of(3,4,5)) {
            text.append("\nrun {} for ").append(bound).append(" but ").append(Math.min(bound,4))
                .append(" Int, ").append(bound).append(" seq\n");
        }
        module = CompUtil.parseEverything_fromFile(A4Reporter.NOP, new HashMap<>(Map.of(FILE, text.toString())), FILE);
        if (module.getAllCommands().size() != 3 || CompUtil.isTemporalModel(module.getAllReachableSigs(), module.getAllCommands().get(0)))
            throw new IllegalArgumentException("Expected a static, command-free declaration context");
        options.solver = SATFactory.DEFAULT;
    }

    private Expr close(Expr body) {
        for (int i = scopes.size()-1; i >= 0; --i) body = scopes.get(i).apply(body);
        return body;
    }

    private boolean impossible(Expr disagreement) throws Exception {
        Expr closed = close(disagreement);
        // A static command cannot license dropping a temporal conjunct or carrier.
        if (closed.hasTemporal()) return false;
        String key = FormulaShape.of(closed).digest();
        Boolean cached = unsatCache.get(key);
        if (cached != null) return cached;
        boolean unsat = true;
        for (Command bound : module.getAllCommands()) {
            ++calls;
            Command cmd = bound.change(bound.formula.and(closed));
            try {
                var solution = TranslateAlloyToKodkod.execute_command(A4Reporter.NOP, module.getAllReachableSigs(), cmd, options);
                if (Objects.requireNonNull(solution).satisfiable()) {
                    unsat = false;
                    break;
                }
            } catch (edu.mit.csail.sdg.alloy4.ErrorType ex) {
                if (!"Analysis cannot be performed since it requires higher-order quantification that could not be skolemized.".equals(ex.msg)) throw ex;
                // The proposed removal has no proof. Keep its operand and retain
                // the obligation; a translator limitation supplies no cache entry.
                unresolved.add(key);
                return false;
            }
        }
        unsatCache.put(key, unsat);
        return unsat;
    }

    private static void flatten(Expr e, List<Expr> parts) {
        e = e.deNOP();
        if (e instanceof ExprList l && l.op == ExprList.Op.AND)
            l.args.forEach(child -> flatten(child, parts));
        else if (e instanceof ExprBinary b && b.op == ExprBinary.Op.AND) {
            flatten(b.left, parts);
            flatten(b.right, parts);
        } else parts.add(e);
    }

    private static int size(FormulaShape node) {
        int count = 1;
        for (var c : node.children()) count += size(c);
        return count;
    }

    private record Term(Expr expr, int size, String digest) {}
    private Term term(Expr booleanTerm) throws Exception {
        FormulaShape shape = FormulaShape.of(close(booleanTerm));
        return new Term(booleanTerm, size(shape), shape.digest());
    }

    private Expr conjunction(Expr original) throws Exception {
        List<Expr> parts = new ArrayList<>();
        flatten(original, parts);
        Map<String, Term> byKey = new HashMap<>();
        for (Expr part : parts) {
            var normalizedParts = new ArrayList<Expr>();
            flatten(normalize(part), normalizedParts);
            for (Expr child : normalizedParts) {
                if (child.hasTemporal() && FormulaShape.noveltyKey(close(child)).tag().equals("TRUE")) {
                    ++removed;
                    continue;
                }
                Term term = term(child);
                if (byKey.putIfAbsent(term.digest, term) != null) ++removed;
            }
        }
        var terms = new ArrayList<>(byKey.values());
        terms.sort(Comparator.comparingInt(Term::size).thenComparing(Term::digest));
        // Remove more complex operands first. A witness for an essential operand remains
        // a witness after subsequent deletions, so a single reverse pass suffices.
        for (int i=terms.size()-1; i >= 0 && terms.size()>1; --i) {
            Expr retained = ExprConstant.TRUE;
            for (int j=0; j<terms.size(); ++j) {
                if (i != j && !terms.get(j).expr.hasTemporal()) retained = retained.and(terms.get(j).expr);
            }
            if (impossible(retained.and(terms.get(i).expr.not()))) {
                terms.remove(i);
                ++removed;
            }
        }
        if (terms.isEmpty()) return ExprConstant.TRUE;
        if (terms.size()==1) return terms.get(0).expr;
        return ExprList.make(original.pos,original.closingBracket,ExprList.Op.AND,terms.stream().map(Term::expr).toList());
    }

    private static boolean carrierExpression(Expr expr) {
        if (expr instanceof Sig) return true;
        if (!(expr instanceof ExprBinary b)) return false;
        return (b.op == ExprBinary.Op.ARROW || b.op == ExprBinary.Op.PLUS || b.op == ExprBinary.Op.INTERSECT)
                && carrierExpression(b.left.deNOP()) && carrierExpression(b.right.deNOP());
    }

    private boolean covers(Expr possibleCarrier, Expr value) throws Exception {
        if (!carrierExpression(possibleCarrier) || possibleCarrier.type().arity() != value.type().arity()) return false;
        if (possibleCarrier == Sig.UNIV || (possibleCarrier instanceof Sig.PrimSig s && !s.builtin && value.type().isSubtypeOf(s.type())))
            return true;
        // Subset signatures can share their parent's type. Prove the inclusion
        // for subset, product and union carriers in the current lexical scope.
        return impossible(value.in(possibleCarrier).not());
    }

    private Expr normalize(Expr e) throws Exception {
        e = e.deNOP();
        if ((e instanceof ExprList l && l.op == ExprList.Op.AND) || (e instanceof ExprBinary b && b.op == ExprBinary.Op.AND))
            return conjunction(e);
        if (e instanceof ExprBinary b) {
            Expr l = normalize(b.left), r = normalize(b.right);
            if (b.op == ExprBinary.Op.INTERSECT) {
                boolean leftCarrier = covers(l,r), rightCarrier = covers(r,l);
                if (leftCarrier || rightCarrier) {
                    ++carriers;
                    if (leftCarrier && rightCarrier) {
                        var a=term(l.some());
                        var bterm=term(r.some());
                        return Comparator.comparingInt(Term::size).thenComparing(Term::digest).compare(a,bterm)<=0 ? l : r;
                    }
                    return leftCarrier ? r : l;
                }
            }
            return b.op.make(b.pos, b.closingBracket,l,r);
        }
        if (e instanceof ExprUnary u) {
            Expr child = normalize(u.sub);
            if (u.op == ExprUnary.Op.NOT && child instanceof ExprUnary inner) {
                if (inner.op == ExprUnary.Op.SOME) return inner.sub.no();
                if (inner.op == ExprUnary.Op.NO) return inner.sub.some();
                if (inner.op == ExprUnary.Op.NOT) return inner.sub;
            }
            return u.op.make(u.pos,child);
        }
        if (e instanceof ExprList l) {
            var args = new ArrayList<Expr>();
            for (Expr child:l.args) args.add(normalize(child));
            return ExprList.make(l.pos,l.closingBracket,l.op,args);
        }
        if (e instanceof ExprCall c) {
            var args = new ArrayList<Expr>();
            for (Expr child:c.args) args.add(normalize(child));
            return ExprCall.make(c.pos,c.closingBracket,c.fun,args,c.extraWeight);
        }
        if (e instanceof ExprITE t) return ExprITE.make(t.pos,normalize(t.cond),normalize(t.left),normalize(t.right));
        if (e instanceof ExprLet l) {
            Expr value = normalize(l.expr);
            scopes.add(body -> ExprLet.make(l.pos,l.var,value,body));
            try { return ExprLet.make(l.pos,l.var,value,normalize(l.sub)); }
            finally { scopes.remove(scopes.size()-1); }
        }
        if (e instanceof ExprQt q) {
            int depth = scopes.size();
            var decls = new ArrayList<Decl>();
            try {
                for (Decl d:q.decls) {
                    var decl = new Decl(d.isPrivate,d.disjoint,d.disjoint2,d.isVar,d.names,normalize(d.expr));
                    decls.add(decl);
                    scopes.add(body -> ExprQt.Op.SOME.make(q.pos,q.closingBracket,List.of(decl),body));
                }
                return q.op.make(q.pos,q.closingBracket,decls,normalize(q.sub));
            } finally { scopes.subList(depth,scopes.size()).clear(); }
        }
        if (e instanceof Sig || e instanceof Sig.Field || e instanceof ExprVar || e instanceof ExprConstant) return e;
        throw new IllegalArgumentException("Unsupported AST kind " + e.getClass().getName());
    }

    private JSONObject key(String input) throws Exception {
        calls = removed = carriers = 0;
        unresolved.clear();
        if (!scopes.isEmpty()) throw new IllegalStateException("Open lexical environment");
        Expr raw = CompUtil.parseOneExpression_fromString(module,input);
        if (!raw.errors.isEmpty() || !raw.type().is_bool) throw new IllegalArgumentException("Expected resolved formula");
        Expr normalized = normalize(raw);
        if (!normalized.errors.isEmpty() || !normalized.type().is_bool) throw new IllegalStateException("Invalid normalized formula");
        FormulaShape key = normalized.hasTemporal() ? FormulaShape.noveltyKey(normalized) : FormulaShape.of(normalized);
        JSONObject result = new JSONObject().put("ast_sha256", FormulaShape.of(raw).digest()).put("normalized_sha256", key.digest())
                    .put("removed_conjuncts",removed).put("removed_carriers",carriers).put("sat_queries",calls);
        if (raw.hasTemporal()) result.put("temporal_repeat", true);
        if (!unresolved.isEmpty()) result.put("unresolved_obligations", new ArrayList<>(unresolved));
        return result;
    }

    public static void main(String[] args) throws Exception {
        try (var reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
            var cache = new LinkedHashMap<String,RewriteNormalizer>(32,.75f,true);
            String line;
            while ((line=reader.readLine())!=null) {
                JSONObject req = new JSONObject(line), reply;
                try {
                    String context = req.getString("context");
                    var worker = cache.computeIfAbsent(context, RewriteNormalizer::new);
                    if (cache.size()>32) cache.remove(cache.keySet().iterator().next());
                    reply = worker.key(req.getString("formula"));
                } catch (Exception | StackOverflowError ex) {
                    reply = new JSONObject().put("error",ex.toString());
                }
                System.out.println(reply.put("id",req.getInt("id")));
            }
        }
    }
}
