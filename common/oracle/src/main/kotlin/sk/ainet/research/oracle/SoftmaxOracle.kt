package sk.ainet.research.oracle

import java.math.BigDecimal
import java.math.MathContext
import java.math.RoundingMode

/**
 * Softmax, log-softmax, cross-entropy, distillation and StableMax for one row of logits, with their
 * gradients, in decimal arithmetic of [BigMath.DIGITS] digits. The inputs are the float32 or
 * float64 numbers a framework was given, taken exactly.
 *
 * The formulas are the definitions. They need no care about cancellation, because fifty digits
 * are more than any difference in this domain loses.
 */
public object SoftmaxOracle {

    private val mc = MathContext(BigMath.DIGITS + 10, RoundingMode.HALF_EVEN)

    /** log softmax(z)_k = z_k − log Σ_j e^{z_j}. */
    public fun logSoftmax(logits: List<BigDecimal>): List<BigDecimal> {
        require(logits.isNotEmpty()) { "A row of logits is not empty" }
        val top = logits.max()
        val sum = logits.fold(BigDecimal.ZERO) { acc, z -> acc.add(BigMath.exp(z.subtract(top, mc)), mc) }
        val logSum = top.add(BigMath.ln(sum), mc)
        return logits.map { it.subtract(logSum, mc) }
    }

    public fun softmax(logits: List<BigDecimal>): List<BigDecimal> = logSoftmax(logits).map { BigMath.exp(it) }

    /** −log softmax(z)_target. */
    public fun crossEntropy(logits: List<BigDecimal>, target: Int): BigDecimal = logSoftmax(logits)[target].negate()

    /**
     * The gradient of [crossEntropy] with respect to the logits: q_k − [k = target]. The entry at
     * the target is formed as −Σ_{j ≠ target} q_j, which is the same number.
     */
    public fun crossEntropyGradient(logits: List<BigDecimal>, target: Int): List<BigDecimal> {
        val q = softmax(logits)
        val others = q.filterIndexed { k, _ -> k != target }.fold(BigDecimal.ZERO) { acc, v -> acc.add(v, mc) }
        return q.mapIndexed { k, v -> if (k == target) others.negate() else v }
    }

    /** The gradient of Σ_k seed_k · log softmax(z)_k: seed_k − q_k Σ_j seed_j. */
    public fun logSoftmaxGradient(logits: List<BigDecimal>, seed: List<BigDecimal>): List<BigDecimal> {
        val q = softmax(logits)
        val total = seed.fold(BigDecimal.ZERO) { acc, v -> acc.add(v, mc) }
        return q.mapIndexed { k, v -> seed[k].subtract(v.multiply(total, mc), mc) }
    }

    /** The gradient of Σ_k seed_k · softmax(z)_k: q_k (seed_k − Σ_j q_j seed_j). */
    public fun softmaxGradient(logits: List<BigDecimal>, seed: List<BigDecimal>): List<BigDecimal> {
        val q = softmax(logits)
        val weighted = q.indices.fold(BigDecimal.ZERO) { acc, j -> acc.add(q[j].multiply(seed[j], mc), mc) }
        return q.mapIndexed { k, v -> v.multiply(seed[k].subtract(weighted, mc), mc) }
    }

    /**
     * Distillation at temperature T: the value T² · KL(p ‖ q) and its gradient T · (q − p) with
     * respect to the student logits, where p = softmax(teacher / T) and q = softmax(student / T).
     */
    public fun distillation(student: List<BigDecimal>, teacher: List<BigDecimal>, temperature: BigDecimal): Pair<BigDecimal, List<BigDecimal>> {
        require(student.size == teacher.size) { "Student and teacher have the same number of classes" }
        val logP = logSoftmax(teacher.map { it.divide(temperature, mc) })
        val logQ = logSoftmax(student.map { it.divide(temperature, mc) })
        val p = logP.map { BigMath.exp(it) }
        val q = logQ.map { BigMath.exp(it) }
        val kl = p.indices.fold(BigDecimal.ZERO) { acc, k -> acc.add(p[k].multiply(logP[k].subtract(logQ[k], mc), mc), mc) }
        val value = temperature.multiply(temperature, mc).multiply(kl, mc)
        return value to p.indices.map { temperature.multiply(q[it].subtract(p[it], mc), mc) }
    }

    /**
     * The function of StableMax (Prieto et al. 2025, arXiv:2501.04697) in place of the exponential:
     * `s(x) = x + 1` for `x ≥ 0` and `1 / (1 − x)` for `x < 0`.
     */
    public fun stableMaxFunction(x: BigDecimal): BigDecimal =
        if (x.signum() >= 0) x.add(BigDecimal.ONE, mc) else BigDecimal.ONE.divide(BigDecimal.ONE.subtract(x, mc), mc)

    /** The derivative of [stableMaxFunction]: `1` for `x ≥ 0`, `1 / (1 − x)²` for `x < 0`. */
    private fun stableMaxDerivative(x: BigDecimal): BigDecimal =
        if (x.signum() >= 0) BigDecimal.ONE else BigDecimal.ONE.divide(BigDecimal.ONE.subtract(x, mc).pow(2, mc), mc)

    /**
     * Cross-entropy over StableMax: the value `−log(s(z_t) / Σ_j s(z_j))` and its gradient
     * `s'(z_k) / Σ_j s(z_j) − [k = target] · s'(z_t) / s(z_t)` with respect to the logits.
     */
    public fun stableMaxCrossEntropy(logits: List<BigDecimal>, target: Int): Pair<BigDecimal, List<BigDecimal>> {
        require(target in logits.indices) { "The target is one of the classes" }
        val s = logits.map { stableMaxFunction(it) }
        val sum = s.fold(BigDecimal.ZERO) { acc, v -> acc.add(v, mc) }
        val value = BigMath.ln(sum).subtract(BigMath.ln(s[target]), mc)
        val gradient = logits.mapIndexed { k, z ->
            val share = stableMaxDerivative(z).divide(sum, mc)
            if (k == target) share.subtract(stableMaxDerivative(z).divide(s[target], mc), mc) else share
        }
        return value to gradient
    }

    /** The margin of the paper: m = z_target − log Σ_{j ≠ target} e^{z_j}. Needs at least two classes. */
    public fun margin(logits: List<BigDecimal>, target: Int): BigDecimal {
        require(logits.size >= 2) { "A margin needs at least two classes" }
        val others = logits.filterIndexed { k, _ -> k != target }
        val top = others.max()
        val sum = others.fold(BigDecimal.ZERO) { acc, z -> acc.add(BigMath.exp(z.subtract(top, mc)), mc) }
        return logits[target].subtract(top.add(BigMath.ln(sum), mc), mc)
    }
}
