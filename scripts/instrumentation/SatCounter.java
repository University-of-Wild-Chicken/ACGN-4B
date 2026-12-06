package frontier;

import java.lang.instrument.ClassFileTransformer;
import java.lang.instrument.Instrumentation;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.ProtectionDomain;
import java.util.Map;
import jdk.internal.org.objectweb.asm.ClassReader;
import jdk.internal.org.objectweb.asm.ClassVisitor;
import jdk.internal.org.objectweb.asm.ClassWriter;
import jdk.internal.org.objectweb.asm.MethodVisitor;
import jdk.internal.org.objectweb.asm.Opcodes;

/** Count observable method entries in the pinned libraries without altering them on disk. */
public final class SatCounter {
    private static MappedByteBuffer counts;
    private record Target(String method, String descriptor, int index) {}
    private static final Map<String, Target> targets = Map.of(
        "org/sat4j/minisat/core/Solver", new Target("isSatisfiable", "(Lorg/sat4j/specs/IVecInt;Z)Z", 0),
        "edu/mit/csail/sdg/translator/TranslateAlloyToKodkod", new Target("execute_command",
            "(Ledu/mit/csail/sdg/alloy4/A4Reporter;Ljava/lang/Iterable;Ledu/mit/csail/sdg/ast/Command;Ledu/mit/csail/sdg/translator/A4Options;)Ledu/mit/csail/sdg/translator/A4Solution;", 1));

    public static void premain(String dir, Instrumentation instrumentation) throws Exception {
        String worker = System.getProperty("sun.java.command", "").split(" ")[0];
        Path path = Path.of(dir, worker + "-" + ProcessHandle.current().pid() + ".bin");
        try (var channel = FileChannel.open(path, StandardOpenOption.CREATE_NEW, StandardOpenOption.READ, StandardOpenOption.WRITE)) {
            counts = channel.map(FileChannel.MapMode.READ_WRITE, 0, 32);
        }
        instrumentation.addTransformer(new ClassFileTransformer() {
            @Override public byte[] transform(ClassLoader loader, String name, Class<?> cls,
                                              ProtectionDomain domain, byte[] original) {
                var target = targets.get(name);
                if (target == null) return null;
                try {
                    var reader = new ClassReader(original);
                    var writer = new ClassWriter(reader, ClassWriter.COMPUTE_MAXS);
                    int[] matched = {0};
                    reader.accept(new ClassVisitor(Opcodes.ASM8, writer) {
                        @Override public MethodVisitor visitMethod(int access, String method, String desc,
                                                                  String sig, String[] exceptions) {
                            var next = super.visitMethod(access, method, desc, sig, exceptions);
                            if (!method.equals(target.method()) || !desc.equals(target.descriptor())) return next;
                            matched[0]++;
                            return new MethodVisitor(Opcodes.ASM8, next) {
                                @Override public void visitCode() {
                                    super.visitCode();
                                    super.visitLdcInsn(target.index());
                                    super.visitMethodInsn(Opcodes.INVOKESTATIC, "frontier/SatCounter", "hit", "(I)V", false);
                                }
                            };
                        }
                    }, 0);
                    if (matched[0] != 1) throw new IllegalStateException("Unexpected matcher count for " + name);
                    return writer.toByteArray();
                } catch (Throwable t) {
                    t.printStackTrace();
                    Runtime.getRuntime().halt(90);
                    return null;
                }
            }
        });
    }

    public static synchronized void hit(int index) {
        increment(index);
        // Includes solver calls made indirectly from within Rewarder.computeReward.
        if (StackWalker.getInstance().walk(frames -> frames.anyMatch(
                f -> f.getClassName().equals("is.fivefivefive.ACGN.learn.Rewarder")))) {
            increment(2 + index);
        }
    }
    private static void increment(int index) {
        int offset = 8 * index;
        counts.putLong(offset, counts.getLong(offset) + 1);
    }
}
