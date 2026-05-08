import React, { useRef, useEffect, useState } from "react";
import { Camera, Wifi, WifiOff, Square, RefreshCcw, CheckCircle, Brain } from "lucide-react";
import { cn } from "@/lib/utils";
import * as tf from "@tensorflow/tfjs";
import { modelService, type PredictionResult } from "@/lib/modelService";
import { preprocessImage, loadImageFromCanvas, disposeTensor } from "@/lib/imagePreprocessing";

interface WebcamCaptureProps {
  onPrediction?: (result: PredictionResult) => void;
  onError?: (error: Error) => void;
  modelLoaded?: boolean;
}

export default function WebcamCapture({ onPrediction, onError, modelLoaded }: WebcamCaptureProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [isActive, setIsActive] = useState(false);
  const [isPredicting, setIsPredicting] = useState(false);
  const [hasPermission, setHasPermission] = useState<boolean | null>(null);
  const [capturedImage, setCapturedImage] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<PredictionResult | null>(null);

  // Request camera permission and start stream
  const startWebcam = async () => {
    try {
      console.log("📹 Requesting camera permission...");
      setCapturedImage(null);
      setLastResult(null);

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "environment",
          width: { ideal: 512 },
          height: { ideal: 512 },
        },
      });

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        setHasPermission(true);
        setIsActive(true);
        console.log("✓ Camera stream started");
      }
    } catch (error) {
      console.error("❌ Camera error:", error);
      setHasPermission(false);
      onError?.(error as Error);
    }
  };

  // Stop webcam
  const stopWebcam = () => {
    console.log("🛑 Stopping camera stream...");

    if (videoRef.current?.srcObject) {
      const tracks = (videoRef.current.srcObject as MediaStream).getTracks();
      tracks.forEach(track => track.stop());
    }

    setIsActive(false);
    console.log("✓ Camera stopped");
  };

  // Capture frame and run prediction
  const handleCapture = async () => {
    if (!videoRef.current || !canvasRef.current || !modelLoaded || isPredicting) {
      return;
    }

    setIsPredicting(true);

    try {
      // Draw video frame to canvas
      const ctx = canvasRef.current.getContext("2d");
      if (!ctx) return;

      const width = videoRef.current.videoWidth;
      const height = videoRef.current.videoHeight;
      canvasRef.current.width = width;
      canvasRef.current.height = height;

      ctx.drawImage(videoRef.current, 0, 0);

      // Save captured image for display
      const imageData = canvasRef.current.toDataURL("image/jpeg");
      setCapturedImage(imageData);

      // Load from canvas for TFJS
      let imageTensor = loadImageFromCanvas(canvasRef.current);

      // Preprocess
      const processedTensor = preprocessImage(imageTensor, 224, true, false);

      // Predict
      console.log("🧠 Running single-shot prediction...");
      const result = await modelService.predict(processedTensor);

      console.log(`✓ Prediction: ${result.disease} (${result.confidence}%)`);
      setLastResult(result);
      onPrediction?.(result);

      // Cleanup
      disposeTensor(processedTensor);
      disposeTensor(imageTensor);
      
      // Stop webcam after capture to save resources/stability
      stopWebcam();
    } catch (error) {
      console.error("❌ Prediction error:", error);
      onError?.(error as Error);
    } finally {
      setIsPredicting(false);
    }
  };

  const retake = () => {
    setCapturedImage(null);
    setLastResult(null);
    startWebcam();
  };

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      stopWebcam();
    };
  }, []);

  return (
    <div className="space-y-6">
      {/* Camera Status */}
      <div className="flex items-center justify-between p-4 rounded-xl bg-slate-100 border border-slate-200">
        <div className="flex items-center gap-3">
          {hasPermission ? (
            <>
              <div className="h-2 w-2 rounded-full bg-green-500 animate-pulse" />
              <span className="font-semibold text-slate-900">
                {isActive ? "Live View" : "Capture Ready"}
              </span>
            </>
          ) : (
            <>
              <WifiOff className="h-5 w-5 text-slate-400" />
              <span className="font-semibold text-slate-600">
                {hasPermission === null ? "Press Start to enable camera" : "Camera access denied"}
              </span>
            </>
          )}
        </div>
        
        {lastResult && (
          <div className="flex items-center gap-2 px-3 py-1 bg-primary/10 rounded-full border border-primary/20">
            <CheckCircle className="h-4 w-4 text-primary" />
            <span className="text-xs font-bold text-primary">Analysis Complete</span>
          </div>
        )}
      </div>

      {/* Video / Captured Image Container */}
      <div className="relative rounded-3xl overflow-hidden bg-slate-900 aspect-video md:aspect-square lg:aspect-video border-4 border-white shadow-2xl ring-1 ring-slate-200 group">
        {capturedImage ? (
          <img
            src={capturedImage}
            alt="Captured Retina"
            className="w-full h-full object-cover"
          />
        ) : (
          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            className={cn(
              "w-full h-full object-cover transition-opacity",
              isActive ? "opacity-100" : "opacity-0"
            )}
          />
        )}

        {/* Prediction Overlay for captured image */}
        {lastResult && capturedImage && (
          <div className="absolute inset-0 bg-black/40 backdrop-blur-[2px] flex flex-col items-center justify-center p-6 text-center animate-in zoom-in-95 duration-300">
             <div className="bg-white/90 backdrop-blur p-8 rounded-[2rem] shadow-2xl border-2 border-primary/20 space-y-4 max-w-sm w-full">
                <div className="bg-primary/10 w-16 h-16 rounded-full flex items-center justify-center mx-auto mb-2">
                   <Brain className="h-8 w-8 text-primary" />
                </div>
                <div className="space-y-1">
                  <p className="text-slate-500 text-xs font-bold uppercase tracking-widest">Diagnostic Result</p>
                  <p className="text-3xl font-black text-slate-900 leading-tight">{lastResult.disease}</p>
                </div>
                <div className="pt-2">
                  <div className="flex items-center justify-between text-sm mb-1">
                    <span className="font-bold text-slate-600">Accuracy Score</span>
                    <span className="font-black text-primary">{lastResult.confidence}%</span>
                  </div>
                  <div className="w-full h-3 bg-slate-200 rounded-full overflow-hidden">
                    <div 
                      className="h-full bg-primary transition-all duration-1000 ease-out"
                      style={{ width: `${lastResult.confidence}%` }}
                    />
                  </div>
                </div>
             </div>
          </div>
        )}

        {/* Overlay when predicting */}
        {isPredicting && (
          <div className="absolute inset-0 flex items-center justify-center bg-primary/20 backdrop-blur-md">
            <div className="bg-white p-8 rounded-3xl shadow-2xl flex flex-col items-center gap-4 text-center">
              <div className="relative h-16 w-16">
                <div className="absolute inset-0 border-4 border-primary/20 rounded-full" />
                <div className="absolute inset-0 border-4 border-primary border-t-transparent rounded-full animate-spin" />
                <Camera className="absolute inset-0 m-auto h-6 w-6 text-primary" />
              </div>
              <div className="space-y-1">
                <p className="font-black text-primary text-xl uppercase tracking-tighter">Capturing...</p>
                <p className="text-slate-500 text-sm">Fine-tuning AI parameters</p>
              </div>
            </div>
          </div>
        )}

        {/* Framing Guides (only when live) */}
        {isActive && !capturedImage && !isPredicting && (
          <div className="absolute inset-0 border-[60px] border-black/10 pointer-events-none flex items-center justify-center">
             <div className="w-64 h-64 border-2 border-white/50 border-dashed rounded-full flex items-center justify-center">
                <div className="w-4 h-4 bg-white/30 rounded-full" />
             </div>
          </div>
        )}
      </div>

      {/* Hidden canvas for frame capture */}
      <canvas ref={canvasRef} className="hidden" />

      {/* Controls */}
      <div className="flex flex-col sm:flex-row gap-4">
        {!isActive && !capturedImage ? (
          <button
            onClick={startWebcam}
            disabled={!modelLoaded}
            className={cn(
              "flex-1 py-5 px-6 rounded-2xl font-black text-xl transition-all flex items-center justify-center gap-3 shadow-xl active:scale-95",
              modelLoaded
                ? "bg-primary text-white hover:bg-primary/90 hover:ring-4 ring-primary/20"
                : "bg-slate-200 text-slate-400 cursor-not-allowed"
            )}
          >
            <Camera className="h-6 w-6" />
            Enable Camera
          </button>
        ) : capturedImage ? (
          <>
            <button
              onClick={retake}
              className="flex-1 py-5 px-6 rounded-2xl font-black text-xl bg-slate-100 text-slate-900 border-2 border-slate-200 hover:bg-white transition-all flex items-center justify-center gap-3 shadow-xl active:scale-95"
            >
              <RefreshCcw className="h-6 w-6" />
              Retake Shot
            </button>
            <button
              onClick={stopWebcam}
              className="px-8 py-5 rounded-2xl font-bold bg-white text-slate-600 border-2 border-slate-100 hover:text-red-600 hover:border-red-100 transition-all shadow-lg active:scale-95"
            >
              Close
            </button>
          </>
        ) : (
          <>
            <button
              onClick={handleCapture}
              className="flex-[2] py-5 px-6 rounded-2xl font-black text-2xl bg-primary text-white hover:bg-primary/90 hover:ring-8 ring-primary/10 transition-all flex items-center justify-center gap-3 shadow-[0_20px_50px_rgba(0,0,0,0.2)] active:scale-95 animate-pulse-subtle"
            >
              <Camera className="h-8 w-8" />
              Capture & Analyze
            </button>
            <button
              onClick={stopWebcam}
              className="flex-1 py-5 px-6 rounded-2xl font-bold text-lg bg-red-50 text-red-600 hover:bg-red-100 transition-all flex items-center justify-center gap-2 shadow-lg active:scale-95"
            >
              <Square className="h-5 w-5" />
              Cancel
            </button>
          </>
        )}
      </div>

      {/* Usage Guide */}
      <div className="p-6 bg-gradient-to-br from-slate-50 to-white rounded-3xl border border-slate-100 shadow-sm space-y-3">
        <h5 className="font-bold text-slate-900 flex items-center gap-2">
           <div className="w-1.5 h-6 bg-primary rounded-full" />
           Capture Guidelines
        </h5>
        <ul className="grid grid-cols-1 md:grid-cols-2 gap-3 text-sm text-slate-600">
           <li className="flex items-start gap-2">
             <div className="w-5 h-5 rounded-full bg-green-100 flex items-center justify-center shrink-0 mt-0.5">
               <span className="text-[10px] font-bold text-green-700">1</span>
             </div>
             Center the retina in the guide circle
           </li>
           <li className="flex items-start gap-2">
             <div className="w-5 h-5 rounded-full bg-green-100 flex items-center justify-center shrink-0 mt-0.5">
               <span className="text-[10px] font-bold text-green-700">2</span>
             </div>
             Ensure even lighting across the eye
           </li>
           <li className="flex items-start gap-2">
             <div className="w-5 h-5 rounded-full bg-green-100 flex items-center justify-center shrink-0 mt-0.5">
               <span className="text-[10px] font-bold text-green-700">3</span>
             </div>
             Keep camera stable during capture
           </li>
           <li className="flex items-start gap-2">
             <div className="w-5 h-5 rounded-full bg-green-100 flex items-center justify-center shrink-0 mt-0.5">
               <span className="text-[10px] font-bold text-green-700">4</span>
             </div>
             AI will process the single clear shot
           </li>
        </ul>
      </div>
    </div>
  );
}
