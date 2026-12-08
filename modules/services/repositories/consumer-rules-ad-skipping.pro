# Consumer R8/ProGuard keep rules for local ad-skipping native runtimes and workers.
# Automatically merged into any app variant (including personal/daily-driver -PforkMinify=true)
# without editing upstream proguard-rules.pro.

-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

-keep class com.k2fsa.sherpa.onnx.** { *; }
-dontwarn com.k2fsa.sherpa.onnx.**

-keep class au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipScanWorker { *; }
