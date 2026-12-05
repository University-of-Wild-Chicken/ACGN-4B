package explorer;

import edu.mit.csail.sdg.ast.*;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.*;

/** A resolved formula tree modulo bound-variable spelling and parser NOOPs. */
record FormulaShape(String tag, List<FormulaShape> children) {
    private FormulaShape(String tag, FormulaShape... children) {
        this(tag, List.of(children));
    }

    static FormulaShape of(Expr expression) {
        return read(expression, new ArrayList<>(), false);
    }

    static FormulaShape noveltyKey(Expr expression) {
        return read(expression, new ArrayList<>(), true).withoutPadding();
    }

    // Primitive sigs denote their own carrier. A subset sig can share a type with
    // its parent without containing all of the parent's atoms.
    private static boolean coversType(Expr carrier, Expr value) {
        return carrier.deNOP() instanceof Sig.PrimSig s && !s.builtin && value.type().arity() == 1
                && value.type().isSubtypeOf(s.type());
    }

    private static FormulaShape read(Expr expression, List<ExprVar> binders, boolean trim) {
        Expr e = expression.deNOP();
        if (e instanceof ExprVar v) {
            for (int i = binders.size() - 1; i >= 0; i--) {
                if (v == binders.get(i)) return new FormulaShape("bound:" + (binders.size() - i));
            }
            throw new IllegalArgumentException("Free variable in closed formula: " + v.label);
        }
        if (e instanceof Sig.Field f) return new FormulaShape("field:" + f.sig.label + "/" + f.label);
        if (e instanceof Sig s) return new FormulaShape("sig:" + s.label);
        if (e instanceof ExprConstant c) {
            if (c.op == ExprConstant.Op.TRUE || c.op == ExprConstant.Op.FALSE) {
                return new FormulaShape(c.op.name());
            }
            return new FormulaShape("const:" + c.op.name() + ":" + c.num + ":" + c.string);
        }
        if (e instanceof ExprUnary u) return new FormulaShape(u.op.name(), read(u.sub, binders, trim));
        if (e instanceof ExprBinary b) {
            if (trim && b.op == ExprBinary.Op.INTERSECT) {
                if (coversType(b.left, b.right)) return read(b.right, binders, true);
                if (coversType(b.right, b.left)) return read(b.left, binders, true);
            }
            return new FormulaShape(b.op.name(), read(b.left, binders, trim), read(b.right, binders, trim));
        }
        if (e instanceof ExprList l) {
            return new FormulaShape(l.op.name(), l.args.stream().map(a -> read(a, binders, trim)).toList());
        }
        if (e instanceof ExprITE t) {
            return new FormulaShape("ite", read(t.cond, binders, trim), read(t.left, binders, trim), read(t.right, binders, trim));
        }
        if (e instanceof ExprCall c) {
            return new FormulaShape("call:" + c.fun.label, c.args.stream().map(a -> read(a, binders, trim)).toList());
        }
        if (e instanceof ExprLet l) {
            var env = new ArrayList<>(binders);
            env.add(l.var);
            return new FormulaShape("let", read(l.expr, binders, trim), read(l.sub, env, trim));
        }
        if (e instanceof ExprQt q) {
            var env = new ArrayList<>(binders);
            var children = new ArrayList<FormulaShape>();
            for (var d : q.decls) {
                String descriptor = "decl:" + d.names.size() + ":" + (d.disjoint != null) + ":"
                        + (d.disjoint2 != null) + ":" + (d.isVar != null);
                children.add(new FormulaShape(descriptor, read(d.expr, env, trim)));
                for (var v : d.names) env.add((ExprVar) v);
            }
            children.add(read(q.sub, env, trim));
            return new FormulaShape("qt:" + q.op.name(), List.copyOf(children));
        }
        throw new IllegalArgumentException("Unsupported AST node " + e.getClass().getName());
    }

    /** Normalize a small explicit family of identity wrappers for the novelty gate only. */
    FormulaShape withoutPadding() {
        var args = children.stream().map(FormulaShape::withoutPadding).toList();
        if (tag.equals("NOT")) {
            FormulaShape child = args.get(0);
            if (child.tag.equals("NOT")) return child.children.get(0);
            if (child.tag.equals("TRUE")) return new FormulaShape("FALSE");
            if (child.tag.equals("FALSE")) return new FormulaShape("TRUE");
        }
        if (args.size() == 2 && args.get(0).equals(args.get(1))) {
            if (Set.of("EQUALS", "IFF", "IN", "IMPLIES").contains(tag)) return new FormulaShape("TRUE");
            if (Set.of("NOT_EQUALS", "NOT_IN").contains(tag)) return new FormulaShape("FALSE");
            if (Set.of("PLUS", "INTERSECT").contains(tag)) return args.get(0);
        }
        if (Set.of("IMPLIES", "IFF").contains(tag)) {
            var lhs = args.get(0);
            var rhs = args.get(1);
            if (lhs.tag.equals("TRUE")) return rhs;
            if (tag.equals("IFF") && rhs.tag.equals("TRUE")) return lhs;
            if (tag.equals("IMPLIES") && (lhs.tag.equals("FALSE") || rhs.tag.equals("TRUE")))
                return new FormulaShape("TRUE");
        }
        if (Set.of("SOME", "NO", "LONE").contains(tag) && args.size() == 1) {
            var operand = args.get(0);
            if (operand.emptySet()) return new FormulaShape(tag.equals("SOME") ? "FALSE" : "TRUE");
        }
        if (tag.equals("PLUS") || tag.equals("INTERSECT")) {
            var operands = new LinkedHashSet<FormulaShape>();
            for (var arg : args) {
                if (arg.tag.equals(tag)) operands.addAll(arg.children);
                else operands.add(arg);
            }
            boolean intersection = tag.equals("INTERSECT");
            if (intersection && operands.stream().anyMatch(FormulaShape::emptySet))
                return operands.stream().filter(FormulaShape::emptySet).findFirst().orElseThrow();
            if (intersection) operands.remove(new FormulaShape("sig:univ"));
            else operands.removeIf(FormulaShape::emptySet);
            if (operands.isEmpty()) return args.get(0);
            if (operands.size() == 1) return operands.iterator().next();
            return new FormulaShape(tag, List.copyOf(operands));
        }
        if (tag.equals("MINUS") && args.get(1).emptySet()) return args.get(0);
        if (tag.equals("AND") || tag.equals("OR")) {
            boolean and = tag.equals("AND");
            var identity = new FormulaShape(and ? "TRUE" : "FALSE");
            var absorbing = new FormulaShape(and ? "FALSE" : "TRUE");
            var kept = new LinkedHashSet<FormulaShape>();
            for (var arg : args) {
                // Alloy commonly flattens these operators, including predicate braces.
                if (arg.tag.equals(tag)) kept.addAll(arg.children);
                else kept.add(arg);
            }
            if (kept.contains(absorbing)) return absorbing;
            kept.remove(identity);
            for (var arg : kept) {
                if (arg.tag.equals("NOT") && kept.contains(arg.children.get(0))) return absorbing;
            }
            if (kept.isEmpty()) return identity;
            if (kept.size() == 1) return kept.iterator().next();
            return new FormulaShape(tag, List.copyOf(kept));
        }
        return new FormulaShape(tag, args);
    }

    private boolean emptySet() {
        return tag.equals("sig:none") || tag.startsWith("const:EMPTYNESS:");
    }

    String digest() throws Exception {
        var hasher = MessageDigest.getInstance("SHA-256");
        hashInto(hasher);
        return HexFormat.of().formatHex(hasher.digest());
    }

    private void hashInto(MessageDigest hasher) {
        byte[] bytes = tag.getBytes(StandardCharsets.UTF_8);
        hasher.update(java.nio.ByteBuffer.allocate(8).putInt(bytes.length).putInt(children.size()).array());
        hasher.update(bytes);
        for (var child : children) child.hashInto(hasher);
    }
}
