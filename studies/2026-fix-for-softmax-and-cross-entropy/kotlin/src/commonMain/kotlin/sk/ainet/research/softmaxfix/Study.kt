package sk.ainet.research.softmaxfix

import sk.ainet.research.kit.Experiment

/** Every experiment of this study, in the order of the paper. */
val experiments: List<Experiment> = listOf(
    E01WorkedExamples,
    E02MarginSweep,
    E03EdgeCases,
    E05LossVariants,
    E13LogitSize,
)

/**
 * The experiments that run in a test on every target and print their records. An experiment that
 * trains a model does not belong here.
 */
val unitLevelExperiments: List<Experiment> = listOf(
    E01WorkedExamples,
    E02MarginSweep,
    E03EdgeCases,
    E05LossVariants,
    E13LogitSize,
)
