import com.sun.source.tree.*;
import com.sun.source.util.*;
import javax.tools.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

/** Independent parse-only syntax count oracle; never runs sampled source. */
public final class RepairPrintJavaOracle {
    static final String[] KEYS = {"function", "branch", "loop", "break", "continue",
        "assignment", "index", "call", "return", "exception_raise", "exception_handler",
        "try", "assert", "literal_null", "literal_number"};

    static final class Counter extends TreeScanner<Void, Void> {
        final Map<String, Integer> counts = new LinkedHashMap<>();
        Counter() { for (String key : KEYS) counts.put(key, 0); }
        void add(String key) { counts.put(key, counts.get(key) + 1); }
        @Override public Void scan(Tree tree, Void context) {
            if (tree == null) return null;
            switch (tree.getKind()) {
                case METHOD: add("function"); break;
                case IF: case CONDITIONAL_EXPRESSION: add("branch"); break;
                case FOR_LOOP: case ENHANCED_FOR_LOOP: case WHILE_LOOP: case DO_WHILE_LOOP: add("loop"); break;
                case BREAK: add("break"); break;
                case CONTINUE: add("continue"); break;
                case ASSIGNMENT: add("assignment"); break;
                case ARRAY_ACCESS: add("index"); break;
                case METHOD_INVOCATION:
                    String select = ((MethodInvocationTree) tree).getMethodSelect().toString();
                    if (!select.equals("this") && !select.equals("super") && !select.endsWith(".super")) add("call");
                    break;
                case RETURN: add("return"); break;
                case THROW: add("exception_raise"); break;
                case CATCH: add("exception_handler"); break;
                case TRY: add("try"); break;
                case ASSERT: add("assert"); break;
                case NULL_LITERAL: add("literal_null"); break;
                case INT_LITERAL: case LONG_LITERAL: case FLOAT_LITERAL: case DOUBLE_LITERAL: add("literal_number"); break;
                default: break;
            }
            return super.scan(tree, context);
        }
    }

    public static void main(String[] args) throws Exception {
        JavaCompiler compiler = ToolProvider.getSystemJavaCompiler();
        if (compiler == null) throw new IllegalStateException("JDK compiler unavailable");
        List<String> paths = Files.readAllLines(Paths.get(args[0]), StandardCharsets.UTF_8);
        System.out.println("file\tparse_errors\tcoordinate\tcount");
        for (String path : paths) {
            DiagnosticCollector<JavaFileObject> diagnostics = new DiagnosticCollector<>();
            try (StandardJavaFileManager manager = compiler.getStandardFileManager(diagnostics, null, StandardCharsets.UTF_8)) {
                Iterable<? extends JavaFileObject> files = manager.getJavaFileObjects(path);
                JavacTask task = (JavacTask) compiler.getTask(null, manager, diagnostics,
                    Arrays.asList("-proc:none", "-encoding", "UTF-8"), null, files);
                Counter counter = new Counter();
                for (CompilationUnitTree unit : task.parse()) counter.scan(unit, null);
                long errors = diagnostics.getDiagnostics().stream().filter(d -> d.getKind() == Diagnostic.Kind.ERROR).count();
                for (String key : KEYS) System.out.println(Paths.get(path).getFileName() + "\t" + errors + "\t" + key + "\t" + counter.counts.get(key));
            }
        }
    }
}
