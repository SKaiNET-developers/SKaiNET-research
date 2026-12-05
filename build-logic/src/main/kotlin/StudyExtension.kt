import org.gradle.api.provider.Property

/** What a study states about itself in its build file: `study { mainClass.set("…") }`. */
abstract class StudyExtension {
    /** The class with `main` that runs and collects the experiments, for example `sk.ainet.research.barron2026.MainKt`. */
    abstract val mainClass: Property<String>
}
