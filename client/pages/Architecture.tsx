import React from "react";
import Layout from "@/components/Layout";
import { 
  ArrowRight, 
  Database, 
  Zap, 
  Brain, 
  Eye, 
  Code2, 
  Shield,
  BarChart3,
  CheckCircle2
} from "lucide-react";

export default function Architecture() {
  const stages = [
    {
      number: "1",
      title: "Image Acquisition",
      description: "Retinal fundus images via upload or real-time camera capture",
      icon: Eye,
      color: "bg-blue-50 text-blue-600 border-blue-200"
    },
    {
      number: "2",
      title: "Preprocessing",
      description: "Resizing, normalization, noise reduction, contrast enhancement",
      icon: Zap,
      color: "bg-purple-50 text-purple-600 border-purple-200"
    },
    {
      number: "3",
      title: "Retinal-ESRGAN",
      description: "Super-resolution enhancement of low-quality images",
      icon: BarChart3,
      color: "bg-indigo-50 text-indigo-600 border-indigo-200"
    },
    {
      number: "4",
      title: "StyleGAN",
      description: "Synthetic image generation for data augmentation",
      icon: Brain,
      color: "bg-cyan-50 text-cyan-600 border-cyan-200"
    },
    {
      number: "5",
      title: "Hybrid Feature Extraction",
      description: "EfficientNet + Inception-V3 + Vision Transformer",
      icon: Code2,
      color: "bg-green-50 text-green-600 border-green-200"
    },
    {
      number: "6",
      title: "Classification & XAI",
      description: "SoftMax Classifier + Grad-CAM explainability",
      icon: CheckCircle2,
      color: "bg-emerald-50 text-emerald-600 border-emerald-200"
    }
  ];

  const architectureComponents = [
    {
      name: "EfficientNet",
      role: "CNN Feature Extractor",
      details: ["Multi-scale feature extraction", "Optimized computational efficiency", "Captures local retinal patterns"],
      color: "border-l-4 border-blue-500"
    },
    {
      name: "Inception-V3",
      role: "Multi-Scale CNN",
      details: ["Parallel convolutional filters", "Lesion detection (varying sizes)", "Complex feature learning"],
      color: "border-l-4 border-purple-500"
    },
    {
      name: "Vision Transformer",
      role: "Global Context Modeling",
      details: ["Long-range dependencies", "Spatial relationships", "Self-attention mechanisms"],
      color: "border-l-4 border-cyan-500"
    },
    {
      name: "Attention Mechanism",
      role: "Disease-Region Focusing",
      details: ["Emphasis on pathological areas", "Reduce false predictions", "Interpretable focus regions"],
      color: "border-l-4 border-green-500"
    }
  ];

  const diseases = [
    { name: "Diabetic Retinopathy", severity: "Critical", icon: "🩸" },
    { name: "Age-Related Macular Degeneration", severity: "High", icon: "👁️" },
    { name: "Glaucoma", severity: "Critical", icon: "⚠️" },
    { name: "Retinal Detachment", severity: "Critical", icon: "🔴" }
  ];

  return (
    <Layout>
      {/* Hero */}
      <section className="bg-gradient-to-b from-slate-900 to-slate-800 text-white py-20">
        <div className="container max-w-6xl mx-auto px-4 text-center space-y-6">
          <div className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-white/10 border border-white/20 text-cyan-300 text-sm font-semibold">
            <Code2 className="h-4 w-4" />
            <span>System Architecture & Methodology</span>
          </div>
          <h1 className="text-5xl font-extrabold tracking-tight">Hybrid CNN-Transformer Architecture</h1>
          <p className="text-xl text-slate-300 max-w-3xl mx-auto font-medium">
            Advanced deep learning system combining convolutional neural networks with vision transformers for precise multi-disease retinal classification
          </p>
        </div>
      </section>

      {/* Processing Pipeline */}
      <section className="py-24 bg-white">
        <div className="container max-w-6xl mx-auto px-4">
          <h2 className="text-4xl font-bold text-slate-900 mb-16 text-center">Processing Pipeline</h2>
          
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mb-16">
            {stages.map((stage, idx) => (
              <div key={idx} className="space-y-4">
                <div className={`${stage.color} p-6 rounded-3xl border flex items-center justify-center h-20`}>
                  <stage.icon className="h-12 w-12" />
                </div>
                <div className="space-y-2">
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-bold text-primary bg-primary/10 px-3 py-1 rounded-full">Step {stage.number}</span>
                  </div>
                  <h3 className="text-xl font-bold text-slate-900">{stage.title}</h3>
                  <p className="text-slate-600 leading-relaxed">{stage.description}</p>
                </div>
                {idx < stages.length - 1 && (
                  <div className="text-center pt-4">
                    <ArrowRight className="h-5 w-5 text-slate-300 mx-auto transform rotate-90 md:rotate-0" />
                  </div>
                )}
              </div>
            ))}
          </div>

          {/* System Architecture Diagram */}
          <div className="bg-slate-50 rounded-3xl p-12 border border-slate-200 overflow-x-auto">
            <div className="min-w-max space-y-6">
              {/* Input */}
              <div className="flex items-center justify-center">
                <div className="bg-white border-2 border-primary rounded-2xl px-8 py-4 font-bold text-slate-900 shadow-lg">
                  Input Image
                </div>
              </div>

              <div className="flex justify-center">
                <ArrowRight className="h-8 w-8 text-slate-400 rotate-90" />
              </div>

              {/* Processing stages */}
              {[
                { name: "Preprocessing", bg: "bg-blue-100 border-blue-300" },
                { name: "Retinal-ESRGAN", bg: "bg-purple-100 border-purple-300" }
              ].map((stage, i) => (
                <div key={i}>
                  <div className="flex items-center justify-center">
                    <div className={`${stage.bg} border-2 rounded-2xl px-8 py-4 font-bold text-slate-900 shadow-lg`}>
                      {stage.name}
                    </div>
                  </div>
                  <div className="flex justify-center">
                    <ArrowRight className="h-8 w-8 text-slate-400 rotate-90" />
                  </div>
                </div>
              ))}

              {/* Parallel Processing */}
              <div className="flex items-stretch justify-center gap-8">
                {[
                  { name: "StyleGAN", bg: "bg-cyan-100 border-cyan-300" },
                  { name: "EfficientNet +\nInception-V3", bg: "bg-green-100 border-green-300" },
                  { name: "Vision\nTransformer", bg: "bg-emerald-100 border-emerald-300" }
                ].map((module, i) => (
                  <div key={i} className={`${module.bg} border-2 rounded-2xl px-6 py-4 font-bold text-slate-900 shadow-lg text-center whitespace-pre-line`}>
                    {module.name}
                  </div>
                ))}
              </div>

              <div className="flex justify-center">
                <ArrowRight className="h-8 w-8 text-slate-400 rotate-90" />
              </div>

              {/* Fusion & Classification */}
              {[
                { name: "Attention Mechanism", bg: "bg-orange-100 border-orange-300" },
                { name: "SoftMax Classifier", bg: "bg-red-100 border-red-300" },
                { name: "Grad-CAM (XAI)", bg: "bg-rose-100 border-rose-300" }
              ].map((stage, i) => (
                <div key={i}>
                  <div className="flex items-center justify-center">
                    <div className={`${stage.bg} border-2 rounded-2xl px-8 py-4 font-bold text-slate-900 shadow-lg`}>
                      {stage.name}
                    </div>
                  </div>
                  {i < 2 && (
                    <div className="flex justify-center">
                      <ArrowRight className="h-8 w-8 text-slate-400 rotate-90" />
                    </div>
                  )}
                </div>
              ))}

              <div className="flex justify-center">
                <ArrowRight className="h-8 w-8 text-slate-400 rotate-90" />
              </div>

              {/* Output */}
              <div className="flex items-center justify-center">
                <div className="bg-primary text-primary-foreground border-2 border-primary rounded-2xl px-8 py-4 font-bold shadow-lg">
                  Classification Result + Heatmap
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Architecture Components */}
      <section className="py-24 bg-slate-50">
        <div className="container max-w-6xl mx-auto px-4">
          <h2 className="text-4xl font-bold text-slate-900 mb-16 text-center">Core Neural Components</h2>
          
          <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
            {architectureComponents.map((comp, idx) => (
              <div key={idx} className={`bg-white p-8 rounded-3xl shadow-lg ${comp.color}`}>
                <div className="space-y-4">
                  <div>
                    <h3 className="text-2xl font-bold text-slate-900">{comp.name}</h3>
                    <p className="text-primary font-semibold text-sm mt-1">{comp.role}</p>
                  </div>
                  <ul className="space-y-3">
                    {comp.details.map((detail, i) => (
                      <li key={i} className="flex items-start gap-3 text-slate-600">
                        <CheckCircle2 className="h-5 w-5 text-primary mt-0.5 shrink-0" />
                        <span>{detail}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Detectable Diseases */}
      <section className="py-24 bg-white">
        <div className="container max-w-6xl mx-auto px-4">
          <h2 className="text-4xl font-bold text-slate-900 mb-4 text-center">Detectable Retinal Diseases</h2>
          <p className="text-slate-600 text-center mb-16 max-w-2xl mx-auto text-lg">
            The system is trained to identify and classify multiple retinal conditions with high accuracy and clinical reliability.
          </p>
          
          <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
            {diseases.map((disease, idx) => (
              <div key={idx} className="bg-gradient-to-br from-slate-50 to-slate-100 p-8 rounded-3xl border border-slate-200 hover:shadow-lg transition-shadow">
                <div className="flex items-start gap-6">
                  <div className="text-5xl">{disease.icon}</div>
                  <div className="space-y-2">
                    <h3 className="text-2xl font-bold text-slate-900">{disease.name}</h3>
                    <div className="inline-flex items-center gap-2 px-4 py-1.5 bg-red-100 text-red-700 rounded-full text-xs font-bold uppercase tracking-wider">
                      <div className="w-2 h-2 bg-red-500 rounded-full" />
                      {disease.severity} Severity
                    </div>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Key Technologies */}
      <section className="py-24 bg-slate-900 text-white">
        <div className="container max-w-6xl mx-auto px-4">
          <h2 className="text-4xl font-bold mb-16 text-center">Key Technologies & Frameworks</h2>
          
          <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
            {[
              {
                title: "Deep Learning Frameworks",
                items: ["TensorFlow", "PyTorch", "CUDA GPU Acceleration"]
              },
              {
                title: "Image Processing",
                items: ["OpenCV", "Pillow", "Image Preprocessing Pipelines"]
              },
              {
                title: "Web & Deployment",
                items: ["React + Vite", "Flask/Streamlit", "RESTful APIs"]
              }
            ].map((tech, idx) => (
              <div key={idx} className="bg-white/10 backdrop-blur p-8 rounded-3xl border border-white/20">
                <h3 className="text-xl font-bold mb-6">{tech.title}</h3>
                <ul className="space-y-3">
                  {tech.items.map((item, i) => (
                    <li key={i} className="flex items-center gap-3 text-slate-200">
                      <Zap className="h-5 w-5 text-cyan-400 shrink-0" />
                      {item}
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* CTA */}
      <section className="py-20 bg-gradient-to-r from-primary to-accent text-white">
        <div className="container max-w-4xl mx-auto text-center space-y-8 px-4">
          <h2 className="text-4xl font-extrabold">Ready to Test the System?</h2>
          <p className="text-xl font-medium text-white/90">
            Upload a retinal fundus image to see the Hybrid CNN-Transformer architecture in action.
          </p>
          <a
            href="/detect"
            className="inline-flex items-center gap-2 bg-white text-primary px-10 py-5 rounded-full text-lg font-bold hover:bg-slate-50 transition-all shadow-xl active:scale-95"
          >
            Start Detection
            <ArrowRight className="h-5 w-5" />
          </a>
        </div>
      </section>
    </Layout>
  );
}
