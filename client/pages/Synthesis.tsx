import React, { useState } from "react";
import Layout from "@/components/Layout";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Sparkles, Download, RefreshCcw, Brain, ShieldCheck, Loader2, Info } from "lucide-react";
import { synthesisService, SynthesisResult } from "@/lib/synthesisService";
import { cn } from "@/lib/utils";

export default function Synthesis() {
  const [results, setResults] = useState<SynthesisResult[]>([]);
  const [isGenerating, setIsGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleGenerate = async () => {
    setIsGenerating(true);
    setError(null);
    try {
      const images = await synthesisService.generateSynthetic(2);
      setResults(images);
    } catch (err) {
      setError("Failed to generate images. Please try again.");
    } finally {
      setIsGenerating(false);
    }
  };

  const downloadImage = async (dataUrl: string, index: number) => {
    try {
      // Convert data URL to Blob for more stable downloading
      const response = await fetch(dataUrl);
      const blob = await response.blob();
      const url = window.URL.createObjectURL(blob);
      
      const link = document.createElement("a");
      link.href = url;
      link.download = `synthetic-retina-${index + 1}.png`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      window.URL.revokeObjectURL(url);
    } catch (err) {
      console.error("Download failed:", err);
      // Fallback to direct download if blob fails
      const link = document.createElement("a");
      link.href = dataUrl;
      link.download = `synthetic-retina-${index + 1}.png`;
      link.click();
    }
  };

  return (
    <Layout>
      <div className="container py-12 space-y-12 animate-in fade-in duration-700">
        {/* Hero Section */}
        <div className="max-w-3xl space-y-4">
          <div className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-primary/10 text-primary text-sm font-bold border border-primary/20">
            <Sparkles className="h-4 w-4" />
            StyleGAN Retina Synthesis
          </div>
          <h1 className="text-5xl md:text-6xl font-black tracking-tighter text-slate-900">
            AI-Powered <span className="text-primary">Image Synthesis</span>
          </h1>
          <p className="text-xl text-slate-600 leading-relaxed">
            Generate high-fidelity synthetic retinal fundus images for clinical research and dataset augmentation. 
            Powered by advanced generative adversarial networks.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
          {/* Generator Controls */}
          <Card className="lg:col-span-1 border-2 border-slate-100 shadow-xl overflow-hidden rounded-[2.5rem]">
            <CardHeader className="bg-slate-50/50 pb-8">
              <div className="bg-white w-12 h-12 rounded-2xl flex items-center justify-center shadow-md mb-4 border border-slate-100">
                <Brain className="h-6 w-6 text-primary" />
              </div>
              <CardTitle className="text-2xl font-bold">Synthesis Engine</CardTitle>
              <CardDescription>Configure StyleGAN parameters</CardDescription>
            </CardHeader>
            <CardContent className="space-y-6 pt-6">
              <div className="space-y-4">
                <div className="p-4 rounded-2xl bg-blue-50 border border-blue-100 text-blue-900 text-sm flex gap-3">
                   <Info className="h-5 w-5 shrink-0 mt-0.5" />
                   <p>Synthetic images help solve class imbalance and privacy concerns in medical research.</p>
                </div>

                <div className="space-y-2">
                  <label className="text-sm font-bold text-slate-700">Model Precision</label>
                  <div className="h-2 w-full bg-slate-100 rounded-full overflow-hidden">
                    <div className="h-full bg-primary w-[85%] rounded-full" />
                  </div>
                  <div className="flex justify-between text-[10px] font-bold text-slate-400 uppercase">
                    <span>Performance</span>
                    <span>High Fidelity</span>
                  </div>
                </div>
              </div>

              <Button 
                onClick={handleGenerate} 
                disabled={isGenerating}
                className="w-full py-8 rounded-[1.5rem] font-black text-xl gap-3 shadow-lg transition-all active:scale-95"
              >
                {isGenerating ? (
                  <>
                    <Loader2 className="h-6 w-6 animate-spin" />
                    Synthesizing...
                  </>
                ) : (
                  <>
                    <RefreshCcw className="h-6 w-6" />
                    Generate Scans
                  </>
                )}
              </Button>

              {synthesisService.isSimulated() && (
                <div className="flex items-center gap-2 justify-center text-amber-600 text-xs font-bold bg-amber-50 py-2 rounded-xl">
                  <ShieldCheck className="h-4 w-4" />
                  Demo Mode: Generating high-quality placeholders
                </div>
              )}
            </CardContent>
          </Card>

          {/* Results Area */}
          <div className="lg:col-span-2 space-y-6">
            {!isGenerating && results.length === 0 && (
              <div className="h-full min-h-[400px] border-4 border-dashed border-slate-100 rounded-[3rem] flex flex-col items-center justify-center text-center p-12 space-y-4">
                <div className="bg-slate-50 p-6 rounded-full group-hover:scale-110 transition-transform">
                  <Sparkles className="h-12 w-12 text-slate-300" />
                </div>
                <div>
                  <h3 className="text-xl font-bold text-slate-900">Ready to Generate</h3>
                  <p className="text-slate-500 max-w-xs">Start the synthesis engine to create synthetic retinal images.</p>
                </div>
              </div>
            )}

            {isGenerating && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6 scale-95 opacity-50 transition-all">
                {[1, 2].map((i) => (
                  <div key={i} className="aspect-square bg-slate-100 rounded-[2.5rem] animate-pulse flex items-center justify-center">
                    <Brain className="h-12 w-12 text-slate-200" />
                  </div>
                ))}
              </div>
            )}

            {results.length > 0 && !isGenerating && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6 animate-in zoom-in-95 duration-500">
                {results.map((res, i) => (
                  <div key={i} className="group relative bg-white rounded-[2.5rem] overflow-hidden shadow-2xl border border-slate-100">
                    <img 
                      src={res.image} 
                      alt={`Synthetic retina ${i+1}`}
                      className="w-full aspect-square object-cover group-hover:scale-105 transition-transform duration-700"
                    />
                    <div className="absolute inset-x-0 bottom-0 p-6 bg-gradient-to-t from-black/80 via-black/40 to-transparent opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-between">
                       <div className="text-white">
                         <p className="text-xs font-bold uppercase tracking-widest text-white/70">Synthetic Scan</p>
                         <p className="text-lg font-black italic">ID: GAN-{Math.random().toString(36).substr(2, 6).toUpperCase()}</p>
                       </div>
                       <Button 
                         variant="secondary" 
                         size="icon" 
                         className="rounded-full shadow-lg"
                         onClick={() => downloadImage(res.image, i)}
                       >
                         <Download className="h-5 w-5" />
                       </Button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Technical Description */}
        <section className="bg-slate-900 text-white rounded-[3rem] p-12 overflow-hidden relative">
          <div className="relative z-10 grid grid-cols-1 md:grid-cols-2 gap-12 items-center">
             <div className="space-y-6">
                <h2 className="text-4xl font-black tracking-tight">How our <span className="text-primary">StyleGAN</span> works</h2>
                <p className="text-slate-400 text-lg leading-relaxed">
                  The architecture decouples the high-level attributes (pose, disease symptoms) from the stochastic variation (vessel texture), 
                  allowing for fine-grained control over the generated images. This ensures clinical relevance while maintaining privacy.
                </p>
                <div className="grid grid-cols-2 gap-4">
                   <div className="p-4 bg-white/5 rounded-2xl border border-white/10">
                      <p className="text-primary font-black text-2xl">512px</p>
                      <p className="text-xs text-slate-500 uppercase font-bold">Resolution</p>
                   </div>
                   <div className="p-4 bg-white/5 rounded-2xl border border-white/10">
                      <p className="text-primary font-black text-2xl">8 layers</p>
                      <p className="text-xs text-slate-500 uppercase font-bold">Architecture</p>
                   </div>
                </div>
             </div>
             <div className="hidden md:block">
                <div className="relative h-64 flex items-center justify-center">
                   <div className="absolute w-48 h-48 bg-primary/20 rounded-full blur-[80px]" />
                   <Sparkles className="h-32 w-32 text-primary animate-pulse" />
                </div>
             </div>
          </div>
          <div className="absolute top-0 right-0 w-96 h-96 bg-primary/10 rounded-full blur-[120px] -mr-48 -mt-48" />
        </section>
      </div>
    </Layout>
  );
}
