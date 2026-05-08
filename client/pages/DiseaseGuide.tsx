import React from "react";
import Layout from "@/components/Layout";
import { AlertCircle, Eye, Heart, Zap, Users, CheckCircle, ArrowRight } from "lucide-react";

export default function DiseaseGuide() {
  const diseases = [
    {
      id: 0,
      name: "Normal Retina",
      severity: "Healthy",
      color: "bg-green-50 border-green-200",
      icon: "✓",
      affects: ["Vision"],
      description: "A healthy retina with no signs of disease or abnormalities",
      symptoms: ["Clear vision", "No visual symptoms"],
      effects: [
        "Maintains normal vision quality",
        "No limitations in daily activities",
        "Good eye health for long-term vision preservation"
      ],
      riskFactors: ["N/A"],
      prevalence: "N/A",
      aiDetection: "Model identifies absence of pathological markers and normal vascular architecture"
    },
    {
      id: 1,
      name: "Diabetic Retinopathy",
      severity: "Critical",
      color: "bg-red-50 border-red-200",
      icon: "🩸",
      affects: ["Vision", "Blood Vessels", "Macula"],
      description: "Progressive eye disease caused by damage to blood vessels in the retina due to diabetes",
      symptoms: [
        "Blurred or fluctuating vision",
        "Floaters (spots in vision)",
        "Dark or empty areas in visual field",
        "Vision loss",
        "Eye pain (advanced cases)"
      ],
      effects: [
        "Damage to retinal blood vessels leading to bleeding",
        "Fluid leakage causing swelling (macular edema)",
        "Significant vision impairment or blindness if untreated",
        "Affects 1 in 3 diabetic patients",
        "Leading cause of blindness in working-age adults"
      ],
      riskFactors: ["Diabetes (Type 1 & 2)", "High blood pressure", "Poor glucose control", "Long diabetes duration", "High cholesterol"],
      prevalence: "35.7 million people worldwide (2021)",
      aiDetection: "Model detects microaneurysms, hemorrhages, hard exudates, and cotton-wool spots characteristic of DR stages"
    },
    {
      id: 2,
      name: "Age-Related Macular Degeneration (AMD)",
      severity: "Critical",
      color: "bg-orange-50 border-orange-200",
      icon: "👁️",
      affects: ["Macula", "Central Vision", "Color Perception"],
      description: "Deterioration of the macula (center of retina) leading to loss of central vision, common in elderly",
      symptoms: [
        "Blurred or distorted central vision",
        "Difficulty reading or recognizing faces",
        "Straight lines appearing wavy or broken",
        "Dark spots in center of vision",
        "Gradual vision loss"
      ],
      effects: [
        "Loss of sharp, detailed central vision",
        "Difficulty with fine motor tasks (reading, sewing)",
        "Impaired facial recognition",
        "Inability to drive safely",
        "Significant impact on quality of life",
        "Affects 196 million people globally (WHO)",
        "Leading cause of blindness in people over 50"
      ],
      riskFactors: ["Age (55+)", "Family history", "Smoking", "High blood pressure", "Obesity", "High cholesterol", "Race (Caucasian)"],
      prevalence: "196 million people globally",
      aiDetection: "Model identifies drusen (yellow deposits), geographic atrophy, and choroidal neovascularization patterns"
    },
    {
      id: 3,
      name: "Glaucoma",
      severity: "Critical",
      color: "bg-purple-50 border-purple-200",
      icon: "⚠️",
      affects: ["Optic Nerve", "Peripheral Vision", "Intraocular Pressure"],
      description: "Progressive optic nerve damage typically associated with elevated intraocular pressure, often called 'silent thief of sight'",
      symptoms: [
        "Often NO early symptoms (critical!)",
        "Gradual loss of peripheral vision",
        "Tunnel vision (advanced)",
        "Blurred vision",
        "Halos around lights",
        "Eye redness (acute angle-closure)"
      ],
      effects: [
        "Irreversible damage to optic nerve fibers",
        "Progressive peripheral vision loss",
        "Eventual central vision loss if untreated",
        "Complete blindness if left untreated",
        "Asymptomatic until significant damage occurs",
        "Affects 76 million people worldwide",
        "Second leading cause of blindness globally",
        "Often called 'silent thief of sight' - no early warning"
      ],
      riskFactors: ["Age (60+)", "Family history", "High intraocular pressure", "Thin corneas", "African/Hispanic descent", "Myopia", "Diabetes"],
      prevalence: "76 million people worldwide",
      aiDetection: "Model detects optic disc cupping, cup-to-disc ratio abnormalities, and retinal nerve fiber layer thinning"
    },
    {
      id: 4,
      name: "Retinal Detachment",
      severity: "Critical",
      color: "bg-red-50 border-red-200",
      icon: "🔴",
      affects: ["Retina", "Vision", "Photoreceptors"],
      description: "Separation of the retina from underlying tissue, causing loss of blood supply and photoreceptor dysfunction",
      symptoms: [
        "Sudden onset of floaters",
        "Sudden flashes of light",
        "Shadow or 'curtain' over visual field",
        "Blurred vision",
        "Vision loss",
        "Rapid progression (emergency!)"
      ],
      effects: [
        "Photoreceptors lose blood supply rapidly",
        "Sudden and severe vision loss",
        "MEDICAL EMERGENCY - can cause permanent blindness if not treated within days",
        "Irreversible damage if treatment delayed",
        "Loss of all vision in affected area if untreated",
        "Affects 1 in 10,000 people annually",
        "Rhegmatogenous (most common), tractional, and exudative types"
      ],
      riskFactors: ["High myopia (nearsightedness)", "Previous eye surgery", "Eye trauma/injury", "Family history", "Age 50-70", "Posterior vitreous detachment"],
      prevalence: "Affects 1 in 10,000 people annually",
      aiDetection: "Model identifies elevated/detached retinal tissue, subretinal fluid, and disrupted retinal contour patterns"
    }
  ];

  return (
    <Layout>
      {/* Hero Section */}
      <section className="bg-gradient-to-b from-slate-900 to-slate-800 text-white py-20">
        <div className="container max-w-6xl mx-auto px-4 text-center space-y-6">
          <div className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-white/10 border border-white/20 text-cyan-300 text-sm font-semibold">
            <Heart className="h-4 w-4" />
            <span>Patient Education & Disease Identification</span>
          </div>
          <h1 className="text-5xl font-extrabold tracking-tight">Retinal Diseases Explained</h1>
          <p className="text-xl text-slate-300 max-w-3xl mx-auto font-medium">
            Comprehensive guide to understanding how retinal diseases affect people and how AI helps with early, accurate detection
          </p>
        </div>
      </section>

      {/* Impact Overview */}
      <section className="py-16 bg-white border-b">
        <div className="container max-w-6xl mx-auto px-4">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-8">
            {[
              { number: "253M+", label: "People affected globally by retinal diseases", icon: Users },
              { number: "1 in 3", label: "Diabetic patients develop retinal complications", icon: AlertCircle },
              { number: "76M", label: "People with Glaucoma", icon: Eye },
              { number: "96%", label: "Disease preventable with early detection", icon: CheckCircle }
            ].map((stat, idx) => (
              <div key={idx} className="text-center space-y-3">
                <div className="flex justify-center">
                  <stat.icon className="h-12 w-12 text-primary" />
                </div>
                <p className="text-3xl font-bold text-slate-900">{stat.number}</p>
                <p className="text-slate-600 font-medium">{stat.label}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Diseases */}
      <section className="py-20 bg-slate-50">
        <div className="container max-w-6xl mx-auto px-4">
          <h2 className="text-4xl font-bold text-slate-900 mb-16 text-center">Detectable Retinal Diseases</h2>
          
          <div className="space-y-12">
            {diseases.map((disease) => (
              <div key={disease.id} className={`${disease.color} border-2 rounded-3xl p-10 shadow-lg`}>
                <div className="space-y-8">
                  {/* Header */}
                  <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-6">
                    <div className="space-y-3">
                      <div className="flex items-center gap-3">
                        <span className="text-5xl">{disease.icon}</span>
                        <div>
                          <h3 className="text-3xl font-bold text-slate-900">{disease.name}</h3>
                          <div className="flex flex-wrap items-center gap-2 mt-2">
                            <span className={`inline-flex items-center gap-1 px-3 py-1 rounded-full text-xs font-bold uppercase tracking-wider ${
                              disease.severity === 'Healthy' 
                                ? 'bg-green-100 text-green-700' 
                                : 'bg-red-100 text-red-700'
                            }`}>
                              <Zap className="h-3 w-3" />
                              {disease.severity}
                            </span>
                            {disease.prevalence !== "N/A" && (
                              <span className="text-xs font-semibold text-slate-500">
                                Global Impact: {disease.prevalence}
                              </span>
                            )}
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Description */}
                  <div className="bg-white/60 p-6 rounded-2xl">
                    <p className="text-lg text-slate-700 leading-relaxed font-medium">{disease.description}</p>
                  </div>

                  {/* Two Column Layout */}
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                    {/* Symptoms */}
                    <div className="space-y-4">
                      <h4 className="text-xl font-bold text-slate-900 flex items-center gap-2">
                        <Eye className="h-5 w-5 text-primary" />
                        Symptoms
                      </h4>
                      <ul className="space-y-2">
                        {disease.symptoms.map((symptom, idx) => (
                          <li key={idx} className="flex items-start gap-3 text-sm text-slate-700 font-medium">
                            <span className="text-primary font-bold mt-1">•</span>
                            {symptom}
                          </li>
                        ))}
                      </ul>
                    </div>

                    {/* Risk Factors */}
                    <div className="space-y-4">
                      <h4 className="text-xl font-bold text-slate-900 flex items-center gap-2">
                        <AlertCircle className="h-5 w-5 text-accent" />
                        Risk Factors
                      </h4>
                      <ul className="space-y-2">
                        {disease.riskFactors.map((factor, idx) => (
                          <li key={idx} className="flex items-start gap-3 text-sm text-slate-700 font-medium">
                            <span className="text-accent font-bold mt-1">▪</span>
                            {factor}
                          </li>
                        ))}
                      </ul>
                    </div>
                  </div>

                  {/* Health Effects */}
                  <div className="bg-white/60 p-6 rounded-2xl space-y-4">
                    <h4 className="text-xl font-bold text-slate-900 flex items-center gap-2">
                      <Heart className="h-5 w-5 text-red-600" />
                      How It Affects People
                    </h4>
                    <ul className="space-y-3">
                      {disease.effects.map((effect, idx) => (
                        <li key={idx} className="flex items-start gap-3 text-slate-700 font-medium">
                          <CheckCircle className="h-5 w-5 text-primary mt-0.5 shrink-0" />
                          <span>{effect}</span>
                        </li>
                      ))}
                    </ul>
                  </div>

                  {/* AI Detection */}
                  <div className="bg-primary/10 border-l-4 border-primary p-6 rounded-2xl space-y-3">
                    <h4 className="font-bold text-slate-900 flex items-center gap-2">
                      <Zap className="h-5 w-5 text-primary" />
                      How Our AI Identifies It
                    </h4>
                    <p className="text-sm text-slate-700 leading-relaxed">{disease.aiDetection}</p>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Early Detection Benefits */}
      <section className="py-20 bg-white">
        <div className="container max-w-6xl mx-auto px-4">
          <h2 className="text-4xl font-bold text-slate-900 mb-16 text-center">Why Early Detection Matters</h2>
          
          <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
            {[
              {
                title: "Vision Preservation",
                items: [
                  "Early treatment can halt disease progression",
                  "Prevents 90%+ of vision loss when detected early",
                  "Maintains quality of life and independence"
                ]
              },
              {
                title: "Cost Effectiveness",
                items: [
                  "Preventive screening costs 10-20x less than treatment",
                  "Avoids expensive emergency interventions",
                  "Reduces burden on healthcare systems"
                ]
              },
              {
                title: "Better Outcomes",
                items: [
                  "More treatment options available early",
                  "Higher success rates of interventions",
                  "Improved long-term vision prognosis"
                ]
              }
            ].map((benefit, idx) => (
              <div key={idx} className="bg-gradient-to-br from-slate-50 to-white p-8 rounded-3xl border border-slate-200 shadow-sm hover:shadow-lg transition-shadow">
                <h3 className="text-2xl font-bold text-slate-900 mb-6">{benefit.title}</h3>
                <ul className="space-y-4">
                  {benefit.items.map((item, i) => (
                    <li key={i} className="flex items-start gap-3 text-slate-600 font-medium">
                      <CheckCircle className="h-5 w-5 text-primary mt-0.5 shrink-0" />
                      {item}
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Screening Recommendations */}
      <section className="py-20 bg-slate-50">
        <div className="container max-w-6xl mx-auto px-4">
          <h2 className="text-4xl font-bold text-slate-900 mb-16 text-center">Screening Recommendations</h2>
          
          <div className="space-y-6">
            {[
              { age: "Ages 18-39", recommendation: "Every 5-10 years (baseline exam)", frequency: "Low Risk" },
              { age: "Ages 40-54", recommendation: "Every 2-4 years", frequency: "Moderate Risk" },
              { age: "Ages 55+", recommendation: "Every 1-2 years", frequency: "High Risk" },
              { age: "Diabetics", recommendation: "Annually (annual dilated exam recommended)", frequency: "Very High Risk" },
              { age: "Family History", recommendation: "Every 1-2 years (consult ophthalmologist)", frequency: "High Risk" },
            ].map((rec, idx) => (
              <div key={idx} className="bg-white p-8 rounded-2xl border-l-4 border-primary shadow-sm hover:shadow-md transition-shadow">
                <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-6">
                  <div className="space-y-2">
                    <p className="text-2xl font-bold text-slate-900">{rec.age}</p>
                    <p className="text-slate-600 font-medium">{rec.recommendation}</p>
                  </div>
                  <div className="inline-flex items-center gap-2 px-4 py-2 bg-slate-100 rounded-full text-sm font-bold text-slate-700">
                    {rec.frequency}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* CTA */}
      <section className="py-20 bg-gradient-to-r from-primary to-accent text-white">
        <div className="container max-w-4xl mx-auto text-center space-y-8 px-4">
          <h2 className="text-4xl font-extrabold">Protect Your Vision Today</h2>
          <p className="text-xl font-medium text-white/90">
            Early detection and treatment can prevent up to 96% of blindness. Schedule your screening now.
          </p>
          <div className="flex flex-col sm:flex-row gap-4 justify-center">
            <a
              href="/detect"
              className="inline-flex items-center justify-center gap-2 bg-white text-primary px-10 py-5 rounded-full text-lg font-bold hover:bg-slate-50 transition-all shadow-xl active:scale-95"
            >
              Start Screening
              <ArrowRight className="h-5 w-5" />
            </a>
            <a
              href="/research"
              className="inline-flex items-center justify-center gap-2 bg-white/20 border-2 border-white text-white px-10 py-5 rounded-full text-lg font-bold hover:bg-white/30 transition-all active:scale-95"
            >
              Learn More
            </a>
          </div>
        </div>
      </section>
    </Layout>
  );
}
