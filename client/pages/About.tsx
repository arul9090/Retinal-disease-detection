import React from "react";
import Layout from "@/components/Layout";
import { Brain, Layers, Activity, Shield, Code, ChevronRight, Zap, Target } from "lucide-react";

export default function About() {
  const architectures = [
    {
      title: "Hybrid CNN-Transformer",
      description: "Combines the local feature extraction of Convolutional Neural Networks (CNNs) with the global context understanding of Vision Transformers (ViT).",
      icon: Brain,
      color: "bg-blue-100 text-blue-600"
    },
    {
      title: "Style GAN Augmentation",
      description: "Utilizes Generative Adversarial Networks to synthesize diverse retinal image variations, improving model performance on rare pathologies.",
      icon: Layers,
      color: "bg-purple-100 text-purple-600"
    },
    {
      title: "Clinical Validation",
      description: "Trained on massive datasets including ODIR and MESSIDOR, benchmarked against human retinal specialists for high sensitivity.",
      icon: Target,
      color: "bg-green-100 text-green-600"
    }
  ];

  return (
    <Layout>
      {/* Hero Section */}
      <section className="bg-slate-900 text-white py-24 md:py-32 relative overflow-hidden">
        <div className="absolute top-0 right-0 w-full h-full -z-0 opacity-20 pointer-events-none">
          <div className="absolute top-1/4 right-0 w-96 h-96 bg-primary rounded-full blur-[150px]" />
          <div className="absolute bottom-1/4 left-0 w-96 h-96 bg-accent rounded-full blur-[150px]" />
        </div>
        
        <div className="container relative z-10 text-center max-w-4xl mx-auto px-4 md:px-6">
          <div className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-white/10 border border-white/20 text-accent text-sm font-semibold mb-8 animate-in fade-in slide-in-from-bottom-4 duration-700">
            <Code className="h-4 w-4" />
            <span>Under the Hood</span>
          </div>
          <h1 className="text-4xl md:text-6xl font-extrabold tracking-tight mb-8 leading-tight">
            The Science Behind <span className="text-transparent bg-clip-text bg-gradient-to-r from-primary to-accent">RetinaVision</span>
          </h1>
          <p className="text-xl md:text-2xl text-slate-300 font-medium leading-relaxed">
            Revolutionizing ophthalmology with cutting-edge computer vision and generative modeling techniques.
          </p>
        </div>
      </section>

      {/* Main Content */}
      <section className="py-24 bg-white">
        <div className="container max-w-6xl mx-auto px-4 md:px-6">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-20 items-start">
            <div className="space-y-12">
              <div className="space-y-6">
                <h2 className="text-3xl font-bold text-slate-900 flex items-center gap-3">
                  <Activity className="h-8 w-8 text-primary" />
                  Research Approach
                </h2>
                <div className="space-y-4 text-slate-600 leading-relaxed">
                  <p>
                    Retinal diseases such as Diabetic Retinopathy, Age-Related Macular Degeneration, Glaucoma, and Retinal Detachment are leading causes of blindness worldwide. Traditional diagnosis relies on manual inspection by ophthalmologists, which is time-consuming, expensive, and prone to human error.
                  </p>
                  <p>
                    Our research addresses critical gaps in existing automated systems by integrating Hybrid CNN-Transformer architecture with StyleGAN augmentation and Retinal-ESRGAN super-resolution. This unified framework overcomes limitations of CNN-only approaches in capturing global retinal context.
                  </p>
                </div>
                <div className="bg-slate-50 p-8 rounded-3xl border border-slate-100 space-y-4 shadow-sm">
                  <h4 className="font-bold text-slate-900">Key Innovations:</h4>
                  <ul className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <li className="flex items-center gap-2 text-sm text-slate-600 font-medium bg-white p-3 rounded-xl shadow-sm border border-slate-100">
                      <Zap className="h-4 w-4 text-accent" />
                      Hybrid CNN-Transformer
                    </li>
                    <li className="flex items-center gap-2 text-sm text-slate-600 font-medium bg-white p-3 rounded-xl shadow-sm border border-slate-100">
                      <Zap className="h-4 w-4 text-accent" />
                      StyleGAN Augmentation
                    </li>
                    <li className="flex items-center gap-2 text-sm text-slate-600 font-medium bg-white p-3 rounded-xl shadow-sm border border-slate-100">
                      <Zap className="h-4 w-4 text-accent" />
                      Retinal-ESRGAN Enhancement
                    </li>
                    <li className="flex items-center gap-2 text-sm text-slate-600 font-medium bg-white p-3 rounded-xl shadow-sm border border-slate-100">
                      <Zap className="h-4 w-4 text-accent" />
                      Grad-CAM Explainability
                    </li>
                  </ul>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-8">
              {architectures.map((arch, idx) => (
                <div key={idx} className="bg-white p-8 rounded-[2.5rem] shadow-xl border border-slate-50 hover:shadow-2xl transition-all group">
                  <div className={`${arch.color} p-5 rounded-2xl w-fit mb-6 transition-transform group-hover:scale-110 duration-300`}>
                    <arch.icon className="h-8 w-8" />
                  </div>
                  <h3 className="text-2xl font-bold mb-4 text-slate-900 group-hover:text-primary transition-colors">{arch.title}</h3>
                  <p className="text-slate-600 leading-relaxed text-lg">{arch.description}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Security Section */}
      <section className="py-24 bg-slate-50">
        <div className="container max-w-4xl mx-auto text-center space-y-12">
          <div className="bg-primary p-6 rounded-full w-fit mx-auto shadow-xl shadow-primary/20">
            <Shield className="h-12 w-12 text-white" />
          </div>
          <div className="space-y-6">
            <h2 className="text-3xl font-extrabold text-slate-900 tracking-tight">HIPAA Compliant & Secure</h2>
            <p className="text-xl text-slate-600 leading-relaxed max-w-2xl mx-auto font-medium">
              We take data privacy seriously. All images are processed securely using end-to-end encryption. No patient-identifiable data is stored on our servers.
            </p>
          </div>
          <div className="space-y-4 pt-8">
            <a
              href="/diseases"
              className="inline-flex items-center gap-2 text-primary font-bold hover:gap-3 transition-all text-xl"
            >
              Learn How Diseases Affect People
              <ChevronRight className="h-6 w-6" />
            </a>
            <br />
            <a
              href="/detect"
              className="inline-flex items-center gap-2 text-accent font-bold hover:gap-3 transition-all text-xl"
            >
              Start Your Screening Now
              <ChevronRight className="h-6 w-6" />
            </a>
          </div>
        </div>
      </section>
    </Layout>
  );
}
