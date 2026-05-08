import React from "react";
import Layout from "@/components/Layout";
import { Activity, Upload, Brain, CheckCircle, ChevronRight, Eye } from "lucide-react";
import { Link } from "react-router-dom";

export default function Index() {
  const steps = [
    {
      title: "Upload Retina Image",
      description: "Securely upload your retinal fundus photography to our cloud-based detection system.",
      icon: Upload,
      color: "bg-blue-100 text-blue-600"
    },
    {
      title: "Neural Analysis",
      description: "Our Hybrid CNN-Transformer architecture processes the image, identifying subtle clinical markers.",
      icon: Brain,
      color: "bg-purple-100 text-purple-600"
    },
    {
      title: "Precision Report",
      description: "Receive a detailed report highlighting potential diseases such as Glaucoma or Diabetic Retinopathy.",
      icon: CheckCircle,
      color: "bg-green-100 text-green-600"
    }
  ];

  const features = [
    {
      title: "Hybrid CNN Transformer",
      description: "Combines the local feature extraction of CNNs with the global context understanding of Transformers for unparalleled accuracy."
    },
    {
      title: "Style GAN Augmentation",
      description: "Leverages generative models to handle diverse clinical datasets and lighting conditions, ensuring robustness across patient demographics."
    },
    {
      title: "Real-time Processing",
      description: "Get preliminary analysis within seconds, significantly reducing the diagnostic time in clinical workflows."
    },
    {
      title: "Clinical-grade Insights",
      description: "Built on high-quality medical datasets and validated by retinal specialists for high sensitivity and specificity."
    }
  ];

  return (
    <Layout>
      {/* Hero Section */}
      <section className="relative pt-20 pb-24 lg:pt-32 lg:pb-40 overflow-hidden">
        <div className="absolute top-0 left-1/2 -translate-x-1/2 w-full max-w-7xl h-full -z-10 opacity-30 pointer-events-none">
          <div className="absolute top-1/4 right-0 w-96 h-96 bg-primary rounded-full blur-[120px] animate-pulse" />
          <div className="absolute bottom-1/4 left-0 w-96 h-96 bg-accent rounded-full blur-[120px] animate-pulse" style={{ animationDelay: '2s' }} />
        </div>

        <div className="container px-4 md:px-6 relative">
          <div className="flex flex-col items-center text-center space-y-10 max-w-4xl mx-auto">
            <div className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-primary/10 border border-primary/20 text-primary text-sm font-semibold animate-in fade-in slide-in-from-bottom-4 duration-700">
              <Activity className="h-4 w-4" />
              <span>Next-Generation Diagnostics</span>
            </div>
            
            <h1 className="text-4xl md:text-6xl lg:text-7xl font-extrabold tracking-tight text-slate-900 animate-in fade-in slide-in-from-bottom-8 duration-700 delay-100">
              Retinal Disease Detection with <span className="text-transparent bg-clip-text bg-gradient-to-r from-primary to-accent">Hybrid AI</span>
            </h1>
            
            <p className="text-xl md:text-2xl text-slate-600 max-w-2xl animate-in fade-in slide-in-from-bottom-12 duration-700 delay-200">
              Revolutionary screening powered by CNN Transformers and Style GAN technology for precise retinal imaging analysis.
            </p>
            
            <div className="flex flex-col sm:flex-row gap-4 pt-4 animate-in fade-in slide-in-from-bottom-16 duration-700 delay-300">
              <Link
                to="/detect"
                className="group inline-flex items-center justify-center gap-2 bg-primary text-primary-foreground px-8 py-4 rounded-full text-lg font-bold shadow-xl shadow-primary/20 hover:shadow-2xl hover:bg-primary/90 transition-all hover:scale-105 active:scale-95"
              >
                Start Free Analysis
                <ChevronRight className="h-5 w-5 group-hover:translate-x-1 transition-transform" />
              </Link>
              <Link
                to="/about"
                className="inline-flex items-center justify-center bg-white text-slate-900 border-2 border-slate-200 px-8 py-4 rounded-full text-lg font-bold hover:bg-slate-50 transition-all active:scale-95"
              >
                Learn About Technology
              </Link>
            </div>
          </div>
        </div>
      </section>

      {/* Steps Section */}
      <section className="py-24 bg-white border-y">
        <div className="container">
          <div className="text-center mb-16">
            <h2 className="text-3xl md:text-4xl font-bold text-slate-900 mb-4">How It Works</h2>
            <p className="text-slate-600 max-w-xl mx-auto text-lg">
              Our advanced workflow ensures that medical professionals and patients get accurate results in three simple steps.
            </p>
          </div>
          
          <div className="grid grid-cols-1 md:grid-cols-3 gap-12 max-w-5xl mx-auto">
            {steps.map((step, idx) => (
              <div key={idx} className="relative flex flex-col items-center text-center group">
                {idx < 2 && (
                  <div className="hidden lg:block absolute top-12 left-full w-full h-0.5 border-t-2 border-dashed border-slate-200 -z-10 -ml-12" />
                )}
                <div className={`${step.color} p-6 rounded-3xl mb-6 shadow-md transition-transform group-hover:scale-110 duration-300`}>
                  <step.icon className="h-10 w-10" />
                </div>
                <h3 className="text-xl font-bold mb-3 text-slate-900">{step.title}</h3>
                <p className="text-slate-600 leading-relaxed">{step.description}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Feature Section */}
      <section className="py-24 bg-slate-50">
        <div className="container">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-20 items-center">
            <div className="relative">
              <div className="relative rounded-[2.5rem] overflow-hidden shadow-2xl bg-white border-4 border-white aspect-square max-w-lg mx-auto">
                <div className="absolute inset-0 bg-gradient-to-tr from-primary/10 to-transparent pointer-events-none" />
                <div className="flex flex-col items-center justify-center h-full p-12 text-center space-y-6">
                  <div className="relative">
                    <div className="absolute inset-0 bg-primary/20 rounded-full blur-2xl animate-pulse" />
                    <Eye className="h-48 w-48 text-primary relative" />
                  </div>
                  <div className="space-y-2">
                    <p className="font-bold text-slate-900 text-xl uppercase tracking-widest">Retina Analysis</p>
                    <p className="text-slate-500 font-medium">Neural processing active...</p>
                  </div>
                </div>
                
                {/* Visual UI elements to simulate AI scanning */}
                <div className="absolute top-1/4 left-1/4 w-32 h-32 border-l-2 border-t-2 border-accent rounded-tl-3xl animate-bounce" />
                <div className="absolute bottom-1/4 right-1/4 w-32 h-32 border-r-2 border-b-2 border-primary rounded-br-3xl animate-bounce" style={{ animationDelay: '1s' }} />
                
                <div className="absolute inset-0 opacity-40 pointer-events-none">
                  <div className="animate-scan" />
                </div>
              </div>
              
              <div className="absolute -bottom-10 -right-10 bg-white p-6 rounded-3xl shadow-xl border border-slate-100 hidden md:block animate-in fade-in zoom-in duration-1000">
                <div className="flex items-center gap-4 mb-3">
                  <div className="bg-green-100 p-2 rounded-full">
                    <CheckCircle className="h-5 w-5 text-green-600" />
                  </div>
                  <p className="font-bold text-slate-900">Diagnosis Accuracy</p>
                </div>
                <p className="text-4xl font-extrabold text-primary tracking-tight">98.4%</p>
                <p className="text-slate-500 text-sm mt-1">Validated clinical performance</p>
              </div>
            </div>

            <div className="space-y-8">
              <div className="space-y-4">
                <h2 className="text-3xl md:text-5xl font-extrabold text-slate-900 tracking-tight leading-tight">
                  Advanced AI Architecture for <span className="text-primary underline decoration-accent/30 underline-offset-8">Precision</span> Screening
                </h2>
                <p className="text-lg text-slate-600 leading-relaxed">
                  Our system is built on the cutting edge of computer vision. By combining multiple neural architectures, we achieve robustness that single-model systems cannot match.
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-6">
                {features.map((feature, idx) => (
                  <div key={idx} className="bg-white p-6 rounded-2xl shadow-sm border border-slate-100 hover:shadow-md transition-all group">
                    <h4 className="font-bold text-slate-900 mb-2 group-hover:text-primary transition-colors">{feature.title}</h4>
                    <p className="text-sm text-slate-500 leading-relaxed">{feature.description}</p>
                  </div>
                ))}
              </div>

              <div className="flex flex-col gap-3 pt-4">
                <Link
                  to="/diseases"
                  className="inline-flex items-center gap-2 text-primary font-bold hover:gap-3 transition-all"
                >
                  Learn About Retinal Diseases
                  <ChevronRight className="h-5 w-5" />
                </Link>
                <Link
                  to="/architecture"
                  className="inline-flex items-center gap-2 text-accent font-bold hover:gap-3 transition-all"
                >
                  Explore System Architecture
                  <ChevronRight className="h-5 w-5" />
                </Link>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* CTA Section */}
      <section className="py-24">
        <div className="container">
          <div className="bg-primary rounded-[3rem] p-12 md:p-20 text-center text-primary-foreground relative overflow-hidden shadow-2xl">
            <div className="absolute top-0 right-0 w-96 h-96 bg-accent/20 rounded-full blur-[100px] -z-0" />
            <div className="absolute bottom-0 left-0 w-96 h-96 bg-white/10 rounded-full blur-[100px] -z-0" />
            
            <div className="relative z-10 max-w-3xl mx-auto space-y-8">
              <h2 className="text-3xl md:text-5xl font-extrabold tracking-tight">Ready to integrate RetinaVision into your workflow?</h2>
              <p className="text-xl text-primary-foreground/80 font-medium">
                Whether you are a researcher or a clinician, our API and dashboard tools are designed to empower your retinal analysis.
              </p>
              <div className="flex flex-col sm:flex-row gap-4 justify-center pt-4">
                <Link
                  to="/detect"
                  className="bg-white text-primary px-10 py-5 rounded-full text-lg font-bold hover:bg-slate-50 transition-all shadow-lg active:scale-95"
                >
                  Try for Free
                </Link>
                <button className="bg-primary-foreground/10 backdrop-blur-md text-primary-foreground border border-primary-foreground/20 px-10 py-5 rounded-full text-lg font-bold hover:bg-primary-foreground/20 transition-all active:scale-95">
                  Contact Sales
                </button>
              </div>
            </div>
          </div>
        </div>
      </section>
    </Layout>
  );
}
