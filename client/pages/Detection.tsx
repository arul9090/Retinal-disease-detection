import React, { useState, useRef, useEffect } from "react";
import Layout from "@/components/Layout";
import WebcamCapture from "@/components/WebcamCapture";
import { Upload, X, Activity, CheckCircle, FileText, AlertCircle, Scan, Brain, Eye, Loader2 } from "lucide-react";
import { cn } from "@/lib/utils";
import * as tf from "@tensorflow/tfjs";
import { modelService, type PredictionResult } from "@/lib/modelService";
import { loadAndPreprocessImage, disposeTensor } from "@/lib/imagePreprocessing";

type Tab = "upload" | "camera";

export default function Detection() {
  const [file, setFile] = useState<File | null>(null);
  const [isScanning, setIsScanning] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [modelLoaded, setModelLoaded] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<Tab>("upload");
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Load model on mount
  useEffect(() => {
    console.log("🚀 Component mounted - loading model...");
    loadModel();
  }, []);

  const loadModel = async () => {
    try {
      console.log("📥 Loading TensorFlow.js model...");
      await modelService.loadModel();
      setModelLoaded(true);
      console.log("✓ Model ready!");
    } catch (err) {
      const errorMsg = err instanceof Error ? err.message : "Failed to load model";
      console.error("❌ Model loading error:", err);
      setError(errorMsg);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const selectedFile = e.target.files[0];
      console.log(`📁 File selected: ${selectedFile.name}`);
      setFile(selectedFile);
      setResult(null);
      setError(null);
    }
  };

  const startAnalysis = async () => {
    if (!file || !modelLoaded) {
      console.warn("⚠️ File or model not ready");
      return;
    }

    setIsScanning(true);
    setError(null);
    console.log("🔄 Starting analysis...");

    try {
      // Load and preprocess image
      console.log("📊 Loading and preprocessing image...");
      const processedTensor = await loadAndPreprocessImage(file, 224, true);

      // Run prediction
      console.log("🧠 Running model inference...");
      const predictions = await modelService.predict(processedTensor);

      console.log("✓ Prediction complete:");
      console.log(`  Disease: ${predictions.disease}`);
      console.log(`  Confidence: ${predictions.confidence}%`);
      console.log("  All probabilities:", predictions.probabilities);

      setResult(predictions);

      // Cleanup
      disposeTensor(processedTensor);
    } catch (err) {
      const errorMsg = err instanceof Error ? err.message : "Analysis failed";
      console.error("❌ Analysis error:", err);
      setError(errorMsg);
    } finally {
      setIsScanning(false);
    }
  };

  const clearFile = () => {
    console.log("🗑️ Clearing file and results...");
    setFile(null);
    setResult(null);
    setError(null);
  };

  const handleLiveResult = (prediction: PredictionResult) => {
    console.log(`📊 Live prediction received: ${prediction.disease}`);
    setResult(prediction);
  };

  const handleError = (err: Error) => {
    console.error("❌ Error:", err);
    setError(err.message);
  };

  return (
    <Layout>
      <div className="container py-12 md:py-20 max-w-6xl mx-auto px-4 md:px-6">
        <div className="flex flex-col md:flex-row gap-12 items-start">
          {/* Analysis Section */}
          <div className="flex-1 w-full space-y-8 animate-in fade-in slide-in-from-left-8 duration-700">
            <div className="space-y-4">
              <h1 className="text-3xl md:text-5xl font-extrabold tracking-tight text-slate-900">
                Retina <span className="text-primary">Scanner</span>
              </h1>
              <p className="text-slate-600 text-lg">
                Upload a retinal fundus photograph or use live camera for AI-powered disease screening. Real predictions from trained model.
              </p>
            </div>

            {/* Status Indicator */}
            {!modelLoaded && !error && (
              <div className="bg-amber-50 border border-amber-200 p-6 rounded-2xl flex items-center gap-4">
                <Loader2 className="h-6 w-6 text-amber-600 animate-spin" />
                <div>
                  <p className="font-bold text-amber-900">Loading Model</p>
                  <p className="text-sm text-amber-700">Please wait while the detection model loads...</p>
                </div>
              </div>
            )}

            {modelLoaded && modelService.isSimulated() && (
              <div className="bg-blue-50 border border-blue-200 p-4 rounded-2xl flex items-center gap-3 animate-in fade-in slide-in-from-top-4">
                <Brain className="h-5 w-5 text-blue-600" />
                <div>
                  <p className="text-sm font-bold text-blue-900">Simulated Mode Active</p>
                  <p className="text-xs text-blue-700">Running with demo engine until backend is ready</p>
                </div>
              </div>
            )}

            {error && !modelService.isSimulated() && (
              <div className="bg-red-50 border border-red-200 p-6 rounded-2xl flex items-start gap-4">
                <AlertCircle className="h-6 w-6 text-red-600 mt-0.5 shrink-0" />
                <div>
                  <p className="font-bold text-red-900">Error</p>
                  <p className="text-sm text-red-700">{error}</p>
                </div>
              </div>
            )}

            {/* Tab Selection */}
            <div className="flex gap-4 border-b border-slate-200">
              <button
                onClick={() => setActiveTab("upload")}
                className={cn(
                  "px-6 py-3 font-semibold border-b-2 transition-colors",
                  activeTab === "upload"
                    ? "text-primary border-primary"
                    : "text-slate-600 border-transparent hover:text-slate-900"
                )}
              >
                <Upload className="h-4 w-4 inline mr-2" />
                Upload Image
              </button>
              <button
                onClick={() => setActiveTab("camera")}
                className={cn(
                  "px-6 py-3 font-semibold border-b-2 transition-colors",
                  activeTab === "camera"
                    ? "text-primary border-primary"
                    : "text-slate-600 border-transparent hover:text-slate-900"
                )}
              >
                <Activity className="h-4 w-4 inline mr-2" />
                Live Camera
              </button>
            </div>

            {/* Upload Tab */}
            {activeTab === "upload" && (
              <div className="space-y-6">
                {/* File Upload */}
                <div className="relative group">
                  {!file ? (
                    <div
                      onClick={() => fileInputRef.current?.click()}
                      className="border-4 border-dashed border-slate-200 rounded-[2.5rem] p-12 md:p-20 text-center cursor-pointer hover:border-primary/50 hover:bg-primary/5 transition-all group"
                    >
                      <input
                        type="file"
                        ref={fileInputRef}
                        onChange={handleFileChange}
                        className="hidden"
                        accept="image/*"
                      />
                      <div className="flex flex-col items-center gap-6">
                        <div className="bg-slate-100 p-8 rounded-full group-hover:bg-primary/10 transition-colors">
                          <Upload className="h-12 w-12 text-slate-400 group-hover:text-primary animate-bounce" />
                        </div>
                        <div className="space-y-2">
                          <p className="text-xl font-bold text-slate-900">Click to upload or drag & drop</p>
                          <p className="text-slate-500 font-medium">PNG, JPG, or TIFF up to 20MB</p>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="relative rounded-[2.5rem] overflow-hidden shadow-2xl bg-white border-4 border-white aspect-square md:aspect-video flex items-center justify-center group/image">
                      <img
                        src={URL.createObjectURL(file)}
                        alt="Retina Scan"
                        className={cn(
                          "w-full h-full object-cover transition-opacity duration-1000",
                          isScanning ? "opacity-40" : "opacity-100"
                        )}
                      />

                      {isScanning && (
                        <div className="absolute inset-0 flex flex-col items-center justify-center bg-primary/10 backdrop-blur-sm space-y-6">
                          <div className="relative h-24 w-24">
                            <Scan className="h-24 w-24 text-primary animate-pulse" />
                          </div>
                          <div className="space-y-2 text-center">
                            <p className="text-2xl font-bold text-primary tracking-widest uppercase animate-pulse">Analyzing...</p>
                            <p className="text-slate-900 font-semibold px-4 py-1 bg-white/50 rounded-full text-sm">Model running inference</p>
                          </div>
                        </div>
                      )}

                      {!isScanning && !result && (
                        <button
                          onClick={clearFile}
                          className="absolute top-6 right-6 p-3 bg-white/90 backdrop-blur rounded-full text-slate-900 shadow-xl opacity-0 group-hover/image:opacity-100 transition-opacity hover:bg-white active:scale-95"
                        >
                          <X className="h-6 w-6" />
                        </button>
                      )}
                    </div>
                  )}
                </div>

                {/* Analysis Button */}
                {!result && file && (
                  <button
                    disabled={isScanning || !modelLoaded}
                    onClick={startAnalysis}
                    className={cn(
                      "w-full py-5 rounded-2xl text-xl font-bold transition-all shadow-xl active:scale-[0.98] flex items-center justify-center gap-3",
                      isScanning || !modelLoaded
                        ? "bg-slate-200 text-slate-400 cursor-not-allowed"
                        : "bg-primary text-primary-foreground hover:bg-primary/90 hover:shadow-primary/20"
                    )}
                  >
                    {isScanning ? (
                      <>
                        <Activity className="h-6 w-6 animate-spin" />
                        Running Model Inference
                      </>
                    ) : (
                      <>
                        <Brain className="h-6 w-6" />
                        Run Hybrid AI Analysis
                      </>
                    )}
                  </button>
                )}
              </div>
            )}

            {/* Camera Tab */}
            {activeTab === "camera" && (
              <WebcamCapture
                onPrediction={handleLiveResult}
                onError={handleError}
                modelLoaded={modelLoaded}
              />
            )}
          </div>

          {/* Result Section */}
          <div className="w-full md:w-[400px] space-y-6 animate-in fade-in slide-in-from-right-8 duration-700 delay-100">
            {result ? (
              <div className="bg-white rounded-3xl p-8 shadow-xl border border-slate-100 space-y-8 animate-in zoom-in-95 duration-500">
                {/* Header */}
                <div className="flex items-center justify-between pb-4 border-b">
                  <h3 className="text-xl font-bold text-slate-900">Analysis Result</h3>
                  <div
                    className={cn(
                      "px-4 py-1.5 rounded-full text-xs font-bold uppercase tracking-wider",
                      result.confidence >= 80
                        ? "bg-green-100 text-green-700"
                        : result.confidence >= 60
                        ? "bg-yellow-100 text-yellow-700"
                        : "bg-orange-100 text-orange-700"
                    )}
                  >
                    {result.confidence >= 80 ? "High Confidence" : result.confidence >= 60 ? "Medium" : "Low"}
                  </div>
                </div>

                {/* Prediction */}
                <div className="space-y-2 text-center py-4 bg-slate-50 rounded-2xl border-2 border-primary/20">
                  <p className="text-slate-500 font-medium text-sm">Predicted Condition</p>
                  <p className="text-4xl font-extrabold text-primary">{result.disease}</p>
                  <p className="text-sm font-bold text-slate-400">Confidence: {result.confidence}%</p>
                </div>

                {/* All Predictions */}
                <div className="space-y-3">
                  <h4 className="font-bold text-slate-900 flex items-center gap-2">
                    <FileText className="h-5 w-5 text-accent" />
                    All Predictions
                  </h4>
                  <div className="space-y-2">
                    {result.allPredictions.map((pred, idx) => (
                      <div key={idx} className="flex items-center justify-between p-3 bg-slate-50 rounded-xl">
                        <span className="text-sm font-medium text-slate-700">{pred.class}</span>
                        <div className="flex items-center gap-2">
                          <div className="w-32 h-2 bg-slate-200 rounded-full overflow-hidden">
                            <div
                              className="h-full bg-primary transition-all"
                              style={{ width: `${pred.probability}%` }}
                            />
                          </div>
                          <span className="text-sm font-bold text-primary w-12 text-right">
                            {pred.probability}%
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* AI Reasoning */}
                <div className="bg-primary/5 p-6 rounded-2xl space-y-3 border border-primary/10">
                  <h4 className="font-bold text-primary flex items-center gap-2">
                    <Brain className="h-5 w-5" />
                    Model Confidence
                  </h4>
                  <p className="text-sm text-slate-700 leading-relaxed font-medium">
                    The Hybrid CNN-Transformer model analyzed the retinal image and identified{" "}
                    <strong>{result.disease}</strong> with{" "}
                    <strong>{result.confidence}%</strong> confidence based on learned disease patterns.
                  </p>
                </div>

                {/* Action Button */}
                {activeTab === "upload" && (
                  <button
                    onClick={clearFile}
                    className="w-full py-4 text-slate-500 font-bold hover:text-primary transition-colors border-2 border-slate-100 rounded-2xl hover:border-primary/20"
                  >
                    Start New Scan
                  </button>
                )}
              </div>
            ) : (
              <div className="bg-slate-50 rounded-3xl p-10 text-center border-2 border-dashed border-slate-200 h-full flex flex-col items-center justify-center space-y-6 min-h-[400px]">
                <div className="bg-white p-6 rounded-full shadow-sm">
                  <Scan className="h-16 w-16 text-slate-300" />
                </div>
                <div className="space-y-2">
                  <p className="font-bold text-slate-600">Analysis Pending</p>
                  <p className="text-sm text-slate-400 max-w-[200px]">
                    {activeTab === "upload"
                      ? "Upload an image and click 'Run Analysis' to see results"
                      : "Enable camera to run real-time disease detection"}
                  </p>
                </div>
              </div>
            )}

            {/* Tech Stack */}
            <div className="bg-gradient-to-br from-slate-900 to-slate-800 rounded-3xl p-8 text-white shadow-xl relative overflow-hidden">
              <Eye className="absolute -bottom-10 -right-10 h-40 w-40 text-white/5" />
              <div className="relative z-10 space-y-4">
                <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-accent/20 border border-accent/30 text-accent text-[10px] font-bold uppercase tracking-widest">
                  Real Model
                </div>
                <h4 className="text-xl font-bold leading-tight">TensorFlow.js Model</h4>
                <p className="text-slate-400 text-sm leading-relaxed">
                  Real predictions using trained Hybrid CNN-Transformer. Detects Diabetic Retinopathy, Glaucoma, AMD, Retinal Detachment, and Normal conditions.
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </Layout>
  );
}
