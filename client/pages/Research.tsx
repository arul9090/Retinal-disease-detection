import React from "react";
import Layout from "@/components/Layout";
import { BookOpen, Download, ExternalLink, FileText, Zap, Award } from "lucide-react";

export default function Research() {
  const researchGaps = [
    {
      title: "Limited Global Context in CNNs",
      description: "Traditional CNNs struggle to capture long-range spatial dependencies across retinal images.",
      solution: "Vision Transformers integrated for global context modeling"
    },
    {
      title: "Poor Performance on Low-Quality Images",
      description: "Mobile and low-cost fundus cameras produce images that degrade classification accuracy.",
      solution: "Retinal-ESRGAN super-resolution enhancement as preprocessing"
    },
    {
      title: "Class Imbalance in Datasets",
      description: "Retinal disease datasets often have imbalanced class distribution affecting model generalization.",
      solution: "StyleGAN-based synthetic image generation for balanced augmentation"
    },
    {
      title: "Lack of Model Explainability",
      description: "Deep learning models often operate as 'black boxes' without clinical interpretability.",
      solution: "Grad-CAM heatmaps for visual explanation of model decisions"
    }
  ];

  const citations = [
    {
      title: "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks",
      authors: "Tan & Le, 2019",
      venue: "ICML",
      focus: "Multi-scale feature extraction with computational efficiency"
    },
    {
      title: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
      authors: "Dosovitskiy et al., 2020",
      venue: "ICLR",
      focus: "Vision Transformer architecture for image classification"
    },
    {
      title: "Rethinking the Inception Architecture for Computer Vision",
      authors: "Szegedy et al., 2016",
      venue: "CVPR",
      focus: "Inception-V3 multi-scale convolutional architecture"
    },
    {
      title: "A Style-Based Generator Architecture for Generative Adversarial Networks",
      authors: "Karras et al., 2018",
      venue: "CVPR",
      focus: "StyleGAN for high-quality synthetic image generation"
    },
    {
      title: "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization",
      authors: "Selvaraju et al., 2017",
      venue: "ICCV",
      focus: "Explainable AI through attention visualization"
    },
    {
      title: "Diabetic Retinopathy Detection using Ensemble Models with Segment Anything Model",
      authors: "Recent Medical AI Research, 2024",
      venue: "IEEE TMI",
      focus: "Multi-disease retinal detection state-of-the-art"
    }
  ];

  const datasets = [
    {
      name: "EyePACS",
      size: "~88,702 images",
      focus: "Diabetic Retinopathy screening at scale",
      url: "https://www.kaggle.com/datasets/mariaherrerot/eyepacs"
    },
    {
      name: "APTOS 2019",
      size: "~5,590 images",
      focus: "Diabetic Retinopathy severity levels",
      url: "https://www.kaggle.com/competitions/aptos2019-blindness-detection"
    },
    {
      name: "Messidor-2",
      size: "~1,474 images",
      focus: "Multi-disease retinal imaging benchmark",
      url: "https://www.adcis.net/en/third-party/messidor2/"
    }
  ];

  const objectives = [
    "Design and develop automated intelligent retinal disease detection system",
    "Enhance low-quality images through Retinal-ESRGAN super-resolution",
    "Generate synthetic retinal images using StyleGAN for balanced datasets",
    "Extract multi-scale features using advanced CNN architectures",
    "Model global dependencies with Vision Transformer integration",
    "Incorporate attention mechanisms for disease-region focusing",
    "Provide explainable predictions using Grad-CAM visualization",
    "Support real-time image input and mobile-based screening",
    "Evaluate using accuracy, precision, recall, F1-score, and AUC-ROC metrics"
  ];

  return (
    <Layout>
      {/* Hero */}
      <section className="bg-gradient-to-b from-slate-900 to-slate-800 text-white py-20">
        <div className="container max-w-6xl mx-auto px-4 text-center space-y-6">
          <div className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-white/10 border border-white/20 text-cyan-300 text-sm font-semibold">
            <BookOpen className="h-4 w-4" />
            <span>Research & Literature</span>
          </div>
          <h1 className="text-5xl font-extrabold tracking-tight">Research Foundation</h1>
          <p className="text-xl text-slate-300 max-w-3xl mx-auto font-medium">
            Comprehensive review of retinal disease detection literature and identification of research gaps addressed by our system
          </p>
        </div>
      </section>

      {/* Project Objectives */}
      <section className="py-24 bg-white">
        <div className="container max-w-6xl mx-auto px-4">
          <h2 className="text-4xl font-bold text-slate-900 mb-16 text-center">Project Objectives</h2>
          
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {objectives.map((objective, idx) => (
              <div key={idx} className="flex items-start gap-4 bg-slate-50 p-6 rounded-2xl border border-slate-200 hover:border-primary/30 transition-colors">
                <Award className="h-6 w-6 text-primary mt-1 shrink-0" />
                <p className="text-slate-700 font-medium">{objective}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Research Gaps */}
      <section className="py-24 bg-slate-50">
        <div className="container max-w-6xl mx-auto px-4">
          <h2 className="text-4xl font-bold text-slate-900 mb-4 text-center">Identified Research Gaps</h2>
          <p className="text-slate-600 text-center mb-16 max-w-3xl mx-auto text-lg">
            Critical limitations in existing retinal disease detection systems that our research addresses.
          </p>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
            {researchGaps.map((gap, idx) => (
              <div key={idx} className="bg-white rounded-3xl p-8 shadow-lg border-l-4 border-primary hover:shadow-xl transition-shadow">
                <h3 className="text-2xl font-bold text-slate-900 mb-3">{gap.title}</h3>
                <div className="space-y-4">
                  <div>
                    <p className="text-sm font-semibold text-slate-500 uppercase tracking-wide mb-2">Challenge</p>
                    <p className="text-slate-600 leading-relaxed">{gap.description}</p>
                  </div>
                  <div className="pt-4 border-t border-slate-200">
                    <p className="text-sm font-semibold text-primary uppercase tracking-wide mb-2">Our Solution</p>
                    <p className="text-slate-700 font-medium">{gap.solution}</p>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Key Citations */}
      <section className="py-24 bg-white">
        <div className="container max-w-6xl mx-auto px-4">
          <h2 className="text-4xl font-bold text-slate-900 mb-16 text-center">Key Research Citations</h2>
          
          <div className="space-y-6">
            {citations.map((citation, idx) => (
              <div key={idx} className="bg-gradient-to-r from-slate-50 to-white p-8 rounded-2xl border border-slate-200 shadow-sm hover:shadow-md transition-shadow">
                <div className="flex flex-col md:flex-row md:items-start md:justify-between gap-6">
                  <div className="space-y-3 flex-1">
                    <h3 className="text-lg font-bold text-slate-900">{citation.title}</h3>
                    <div className="space-y-1">
                      <p className="text-sm font-semibold text-slate-500">{citation.authors}</p>
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="inline-block px-3 py-1 bg-primary/10 text-primary text-xs font-bold rounded-full">
                          {citation.venue}
                        </span>
                        <span className="text-xs text-slate-500">{citation.focus}</span>
                      </div>
                    </div>
                  </div>
                  <button className="inline-flex items-center gap-2 text-primary font-bold hover:gap-3 transition-all whitespace-nowrap">
                    View Paper
                    <ExternalLink className="h-4 w-4" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Datasets */}
      <section className="py-24 bg-slate-50">
        <div className="container max-w-6xl mx-auto px-4">
          <h2 className="text-4xl font-bold text-slate-900 mb-16 text-center">Training Datasets</h2>
          
          <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
            {datasets.map((dataset, idx) => (
              <div key={idx} className="bg-white rounded-3xl p-8 shadow-lg hover:shadow-xl transition-all group">
                <div className="space-y-6">
                  <div className="bg-primary/10 p-4 rounded-2xl">
                    <FileText className="h-8 w-8 text-primary" />
                  </div>
                  <div className="space-y-3">
                    <h3 className="text-2xl font-bold text-slate-900">{dataset.name}</h3>
                    <div className="space-y-2">
                      <div>
                        <p className="text-sm font-semibold text-slate-500 uppercase tracking-wide">Dataset Size</p>
                        <p className="text-lg font-bold text-primary">{dataset.size}</p>
                      </div>
                      <div>
                        <p className="text-sm font-semibold text-slate-500 uppercase tracking-wide">Focus</p>
                        <p className="text-slate-600">{dataset.focus}</p>
                      </div>
                    </div>
                  </div>
                  <a
                    href={dataset.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-2 text-primary font-bold hover:gap-3 transition-all"
                  >
                    Access Dataset
                    <ExternalLink className="h-4 w-4" />
                  </a>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Technical Specifications */}
      <section className="py-24 bg-white">
        <div className="container max-w-6xl mx-auto px-4">
          <h2 className="text-4xl font-bold text-slate-900 mb-16 text-center">Technical Specifications</h2>
          
          <div className="grid grid-cols-1 md:grid-cols-2 gap-12">
            <div className="space-y-8">
              <div className="space-y-4">
                <h3 className="text-2xl font-bold text-slate-900 flex items-center gap-3">
                  <Zap className="h-6 w-6 text-primary" />
                  Hardware Requirements
                </h3>
                <div className="space-y-3 ml-9">
                  {[
                    "Processor: Intel Core i5/i7 or equivalent",
                    "GPU: NVIDIA RTX 3060 or above",
                    "RAM: 16 GB minimum",
                    "Storage: 100 GB minimum",
                    "Camera: Webcam or Mobile Camera"
                  ].map((req, i) => (
                    <p key={i} className="text-slate-600 font-medium">{req}</p>
                  ))}
                </div>
              </div>
            </div>

            <div className="space-y-8">
              <div className="space-y-4">
                <h3 className="text-2xl font-bold text-slate-900 flex items-center gap-3">
                  <Zap className="h-6 w-6 text-primary" />
                  Software Stack
                </h3>
                <div className="space-y-3 ml-9">
                  {[
                    "Python 3.9+",
                    "TensorFlow / PyTorch",
                    "OpenCV, NumPy, Pandas",
                    "Flask / Streamlit",
                    "CUDA Toolkit for GPU"
                  ].map((tech, i) => (
                    <p key={i} className="text-slate-600 font-medium">{tech}</p>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* CTA */}
      <section className="py-20 bg-gradient-to-r from-primary via-accent to-primary text-white">
        <div className="container max-w-4xl mx-auto text-center space-y-8 px-4">
          <h2 className="text-4xl font-extrabold">Ready to Explore the Architecture?</h2>
          <p className="text-xl font-medium text-white/90">
            View the detailed system architecture and processing pipeline.
          </p>
          <div className="flex flex-col sm:flex-row gap-4 justify-center">
            <a
              href="/architecture"
              className="inline-flex items-center justify-center gap-2 bg-white text-primary px-10 py-5 rounded-full text-lg font-bold hover:bg-slate-50 transition-all shadow-xl active:scale-95"
            >
              View Architecture
              <ExternalLink className="h-5 w-5" />
            </a>
            <a
              href="/detect"
              className="inline-flex items-center justify-center gap-2 bg-white/20 border-2 border-white text-white px-10 py-5 rounded-full text-lg font-bold hover:bg-white/30 transition-all active:scale-95"
            >
              Try Detection
            </a>
          </div>
        </div>
      </section>
    </Layout>
  );
}
