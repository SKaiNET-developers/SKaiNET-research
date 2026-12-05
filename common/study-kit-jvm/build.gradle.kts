plugins {
    id("org.jetbrains.kotlin.jvm")
}

kotlin {
    jvmToolchain(21)
    explicitApi()
}

dependencies {
    api(project(":common:study-kit"))
    testImplementation(kotlin("test"))
}

tasks.test {
    useJUnitPlatform()
}
