# Fork-specific R8/ProGuard keep rules for local Sherpa-ONNX ASR/VAD and ad-skipping components.
# Applied only when building personal/daily-driver with -PforkMinify=true.

# Sherpa-ONNX on-device speech recognition & Silero VAD JNI bindings
-keep class com.k2fsa.sherpa.onnx.** { *; }
-dontwarn com.k2fsa.sherpa.onnx.**

# HiltWorker used for background download ad-skipping scans
-keep class au.com.shiftyjelly.pocketcasts.repositories.adskipping.AdSkipScanWorker { *; }
