package sk.ainet.research.kit.jvm

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.TimeUnit

/**
 * Compiles a StableHLO module with IREE and runs it, through the wrapper `bin/iree-run` of
 * SKaiNET-IREE-tools, which runs the pinned IREE in a container.
 *
 * The wrapper is found in the directory named by the environment variable `SKAINET_IREE_TOOLS`,
 * or in `SKaiNET-IREE-tools` beside the repository. An experiment that uses IREE is not part of
 * the experiments that run by default: it needs Docker and the image.
 *
 * @param workDirectory where the module, the compiled module and the output are written; the
 *   wrapper mounts it into the container
 */
public class Iree(private val workDirectory: Path, private val tools: Path = locateTools()) {

    init {
        Files.createDirectories(workDirectory)
        require(Files.isExecutable(tools)) { "The IREE wrapper is not executable: $tools" }
    }

    /** The version of IREE the wrapper pins, from `versions.env` of the tools, or null when it is not stated there. */
    public val version: String? by lazy {
        val file = tools.parent.parent.resolve("versions.env")
        if (!Files.exists(file)) null
        else Files.readAllLines(file).firstNotNullOfOrNull { line ->
            Regex("""^\s*(?:export\s+)?IREE_VERSION\s*=\s*"?([^"\s#]+)"?""").find(line)?.groupValues?.get(1)
        }
    }

    /**
     * Writes [mlir] as `<name>.mlir` and compiles it for the CPU of the container (`llvm-cpu`).
     * Returns the file name of the compiled module, relative to the work directory.
     */
    public fun compile(name: String, mlir: String, backend: String = "llvm-cpu"): String {
        Files.writeString(workDirectory.resolve("$name.mlir"), mlir)
        val result = run(
            "compiler", "compile", "--", "--iree-input-type=stablehlo", "--iree-hal-target-backends=$backend",
            "$name.mlir", "-o", "$name.vmfb",
        )
        check(result.exit == 0) { "IREE could not compile $name:\n${result.error.takeLast(3000)}" }
        return "$name.vmfb"
    }

    /**
     * Runs [function] of a compiled module on one input and returns the values of its result.
     *
     * @param input the input in the notation of `iree-run-module`, for example `2x3xf32=1,2,3,4,5,6`
     */
    public fun run(module: String, function: String, input: String, device: String = "local-task"): DoubleArray {
        val output = module.removeSuffix(".vmfb") + ".out.npy"
        Files.deleteIfExists(workDirectory.resolve(output))
        val arguments = listOf("compiler", "run-module", "--module=$module", "--function=$function", "--device=$device", "--input=$input")
        val binary = run(*(arguments + "--output=@$output").toTypedArray())
        if (binary.exit == 0) return readNpy(workDirectory.resolve(output))
        // run-module cannot write bf16 as .npy. Its text has six digits, more than bf16 holds.
        check("unsupported data encoding" in binary.error) { "IREE could not run $function:\n${binary.error.takeLast(3000)}" }
        val text = run(*arguments.toTypedArray())
        check(text.exit == 0) { "IREE could not run $function:\n${text.error.takeLast(3000)}" }
        return parseText(text.output)
    }

    private class Result(val exit: Int, val output: String, val error: String)

    private fun run(vararg arguments: String): Result {
        val out = Files.createTempFile("iree", ".out")
        val err = Files.createTempFile("iree", ".err")
        try {
            val process = ProcessBuilder(listOf(tools.toString()) + arguments)
                .directory(workDirectory.toFile())
                .redirectOutput(out.toFile())
                .redirectError(err.toFile())
                .start()
            check(process.waitFor(20, TimeUnit.MINUTES)) { "IREE did not finish in 20 minutes: ${arguments.take(3)}" }
            return Result(process.exitValue(), Files.readString(out), Files.readString(err))
        } finally {
            Files.deleteIfExists(out)
            Files.deleteIfExists(err)
        }
    }

    public companion object {

        /** `bin/iree-run` of SKaiNET-IREE-tools, from `SKAINET_IREE_TOOLS` or beside the repository. */
        public fun locateTools(): Path {
            val named = System.getenv("SKAINET_IREE_TOOLS")?.let { Path.of(it, "bin", "iree-run") }
            if (named != null) return named
            var directory: Path? = Path.of("").toAbsolutePath()
            while (directory != null) {
                val candidate = directory.resolve("SKaiNET-IREE-tools").resolve("bin").resolve("iree-run")
                if (Files.exists(candidate)) return candidate
                directory = directory.parent
            }
            error("SKaiNET-IREE-tools was not found: set SKAINET_IREE_TOOLS to its directory, or clone it beside this repository")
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
