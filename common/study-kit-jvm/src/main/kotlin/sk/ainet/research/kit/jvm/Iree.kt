package sk.ainet.research.kit.jvm

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.TimeUnit

/**
 * Compiles a StableHLO module with IREE and runs it.
 *
 * IREE is reached in one of two ways, see [locate]:
 * - the wrapper `tools/iree/bin/iree-run` of this repository, which runs the pinned IREE in a
 *   container and builds the image when it is missing;
 * - the programs `iree-compile` and `iree-run-module` themselves, as the Python packages
 *   `iree-base-compiler` and `iree-base-runtime` install them.
 *
 * An experiment that uses IREE is not part of the experiments that run by default.
 *
 * @param workDirectory where the module, the compiled module and the output are written; with
 *   the wrapper it is mounted into the container
 */
public class Iree(private val workDirectory: Path, private val launcher: Launcher = locate()) {

    /** How the two programs of IREE are started. */
    public sealed interface Launcher {
        /** The command line that runs `iree-compile` with [arguments]. */
        public fun compile(arguments: List<String>): List<String>

        /** The command line that runs `iree-run-module` with [arguments]. */
        public fun runModule(arguments: List<String>): List<String>
    }

    /** The programs in [directory], or on the `PATH` when it is null. */
    public class Programs(private val directory: Path? = null) : Launcher {
        private fun program(name: String): String = directory?.resolve(name)?.toString() ?: name
        override fun compile(arguments: List<String>): List<String> = listOf(program("iree-compile")) + arguments
        override fun runModule(arguments: List<String>): List<String> = listOf(program("iree-run-module")) + arguments
    }

    /** The wrapper `bin/iree-run` of `tools/iree`, at [script]; `versions.env` is beside its `bin`. */
    public class Wrapper(public val script: Path) : Launcher {
        init {
            require(Files.isExecutable(script)) { "The IREE wrapper is not executable: $script" }
        }
        override fun compile(arguments: List<String>): List<String> = listOf(script.toString(), "compiler", "compile", "--") + arguments
        override fun runModule(arguments: List<String>): List<String> = listOf(script.toString(), "compiler", "run-module") + arguments
    }

    init {
        Files.createDirectories(workDirectory)
    }

    /**
     * The version of IREE: from `versions.env` beside the wrapper, or from `iree-compile --version`.
     * Null when neither states one.
     */
    public val version: String? by lazy {
        val stated = (launcher as? Wrapper)?.script?.parent?.parent?.resolve("versions.env")?.takeIf { Files.exists(it) }?.let { file ->
            Files.readAllLines(file).firstNotNullOfOrNull { line ->
                Regex("""^\s*(?:export\s+)?IREE_VERSION\s*=\s*"?([^"\s#]+)"?""").find(line)?.groupValues?.get(1)
            }
        }
        stated ?: run(launcher.compile(listOf("--version"))).let { result ->
            Regex("""\b(\d+\.\d+\.\d+[0-9A-Za-z.]*)""").find(result.output + result.error)?.groupValues?.get(1)
        }
    }

    /**
     * Writes [mlir] as `<name>.mlir` and compiles it for the CPU of the container (`llvm-cpu`).
     * Returns the file name of the compiled module, relative to the work directory.
     */
    public fun compile(name: String, mlir: String, backend: String = "llvm-cpu"): String =
        when (val compilation = tryCompile(name, mlir, backend)) {
            is Compilation.Compiled -> compilation.module
            is Compilation.Refused -> error("IREE could not compile $name:\n${compilation.errors.joinToString("\n")}\n${compilation.log.takeLast(3000)}")
        }

    /** What `iree-compile` made of a module. */
    public sealed interface Compilation {
        /** The file name of the compiled module, relative to the work directory. */
        public data class Compiled(val module: String) : Compilation

        /**
         * The compiler refused the module. [errors] are its lines with `error:`, the first one the
         * most specific; [log] is everything it wrote, which can end in a long dump of the module.
         */
        public data class Refused(val errors: List<String>, val log: String) : Compilation
    }

    /** As [compile], but a module the compiler refuses is a result, not an exception. */
    public fun tryCompile(name: String, mlir: String, backend: String = "llvm-cpu"): Compilation {
        Files.writeString(workDirectory.resolve("$name.mlir"), mlir)
        val result = run(
            launcher.compile(listOf("--iree-input-type=stablehlo", "--iree-hal-target-backends=$backend", "$name.mlir", "-o", "$name.vmfb")),
        )
        if (result.exit == 0) return Compilation.Compiled("$name.vmfb")
        val errors = result.error.lines().map { it.trim() }.filter { "error:" in it }.distinct()
        return Compilation.Refused(errors, result.error)
    }

    /**
     * Runs [function] of a compiled module on one input and returns the values of its result.
     *
     * @param input the input in the notation of `iree-run-module`, for example `2x3xf32=1,2,3,4,5,6`
     */
    public fun run(module: String, function: String, input: String, device: String = "local-task"): DoubleArray {
        val output = module.removeSuffix(".vmfb") + ".out.npy"
        Files.deleteIfExists(workDirectory.resolve(output))
        val arguments = listOf("--module=$module", "--function=$function", "--device=$device", "--input=$input")
        val binary = run(launcher.runModule(arguments + "--output=@$output"))
        if (binary.exit == 0) return readNpy(workDirectory.resolve(output))
        // run-module cannot write bf16 as .npy. Its text has six digits, more than bf16 holds.
        check("unsupported data encoding" in binary.error) { "IREE could not run $function:\n${binary.error.takeLast(3000)}" }
        val text = run(launcher.runModule(arguments))
        check(text.exit == 0) { "IREE could not run $function:\n${text.error.takeLast(3000)}" }
        return parseText(text.output)
    }

    private class Result(val exit: Int, val output: String, val error: String)

    private fun run(command: List<String>): Result {
        val out = Files.createTempFile("iree", ".out")
        val err = Files.createTempFile("iree", ".err")
        try {
            val process = ProcessBuilder(command)
                .directory(workDirectory.toFile())
                .redirectOutput(out.toFile())
                .redirectError(err.toFile())
                .start()
            check(process.waitFor(20, TimeUnit.MINUTES)) { "IREE did not finish in 20 minutes: ${command.take(4)}" }
            return Result(process.exitValue(), Files.readString(out), Files.readString(err))
        } finally {
            Files.deleteIfExists(out)
            Files.deleteIfExists(err)
        }
    }

    public companion object {

        /**
         * Where IREE is, in this order:
         * 1. the wrapper in the directory named by the environment variable `SKAINET_IREE_TOOLS`
         *    (a directory with `bin/iree-run` and `versions.env`);
         * 2. the wrapper of this repository, `tools/iree/bin/iree-run`, found from the working
         *    directory upwards;
         * 3. `iree-compile` and `iree-run-module` on the `PATH`.
         */
        public fun locate(): Launcher {
            System.getenv("SKAINET_IREE_TOOLS")?.let { return Wrapper(Path.of(it, "bin", "iree-run")) }
            var directory: Path? = Path.of("").toAbsolutePath()
            while (directory != null) {
                val candidate = directory.resolve("tools").resolve("iree").resolve("bin").resolve("iree-run")
                if (Files.isExecutable(candidate)) return Wrapper(candidate)
                directory = directory.parent
            }
            val onPath = System.getenv("PATH").orEmpty().split(java.io.File.pathSeparator).filter { it.isNotEmpty() }
                .any { Files.isExecutable(Path.of(it, "iree-compile")) && Files.isExecutable(Path.of(it, "iree-run-module")) }
            if (onPath) return Programs()
            error(
                "IREE was not found: tools/iree/bin/iree-run of this repository is missing, SKAINET_IREE_TOOLS is not set, " +
                    "and iree-compile and iree-run-module are not on the PATH."
            )
        }

        /** The values of a `.npy` file of floats (f2, f4, f8) or integers, in the order of the file. */
        public fun readNpy(file: Path): DoubleArray {
            val bytes = Files.readAllBytes(file)
            require(bytes.size > 10 && bytes[0] == 0x93.toByte() && String(bytes, 1, 5, Charsets.ISO_8859_1) == "NUMPY") { "Not a .npy file: $file" }
            val major = bytes[6].toInt()
            val little = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val headerLength = if (major == 1) little.getShort(8).toInt() and 0xFFFF else little.getInt(8)
            val start = if (major == 1) 10 else 12
            val header = String(bytes, start, headerLength, Charsets.ISO_8859_1)
            val type = Regex("'descr': *'([^']+)'").find(header)?.groupValues?.get(1) ?: error("No descr in the header of $file")
            little.position(start + headerLength)
            val width = type.last().digitToInt()
            val count = little.remaining() / width
            return DoubleArray(count) {
                when (type) {
                    "<f2" -> java.lang.Float.float16ToFloat(little.getShort()).toDouble()
                    "<f4" -> little.getFloat().toDouble()
                    "<f8" -> little.getDouble()
                    "<i4" -> little.getInt().toDouble()
                    "<i8" -> little.getLong().toDouble()
                    "|i1" -> little.get().toDouble()
                    else -> error("No reader for the element type '$type' of $file")
                }
            }
        }

        /** The values of the text `iree-run-module` prints for a result: `2x3xbf16=[1 2 3][4 5 6]`. */
        public fun parseText(output: String): DoubleArray {
            val line = output.lineSequence().firstOrNull { Regex("""^[0-9x]*x?[a-z]+[0-9]+=""").containsMatchIn(it) }
                ?: error("No result in the output of iree-run-module:\n${output.takeLast(1000)}")
            // The result may run over several lines; take everything from its start.
            val from = output.indexOf(line)
            val body = output.substring(from).substringAfter('=')
            return body.split(Regex("""[\s,\[\]]+""")).filter { it.isNotEmpty() }
                .takeWhile { it.first().isDigit() || it.first() in "-+.inN" }
                .map { it.replace("-nan", "NaN").replace("nan", "NaN").replace("inf", "Infinity").toDouble() }
                .toDoubleArray()
        }
    }
}
