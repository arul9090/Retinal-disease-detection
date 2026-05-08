import React from "react";
import { Link, useLocation } from "react-router-dom";
import { cn } from "@/lib/utils";
import { Eye, Activity, Shield, Info, Home } from "lucide-react";

interface LayoutProps {
  children: React.ReactNode;
}

export default function Layout({ children }: LayoutProps) {
  const location = useLocation();

  const navItems = [
    { label: "Home", path: "/", icon: Home },
    { label: "Scan Retina", path: "/detect", icon: Activity },
    { label: "AI Synthesis", path: "/synthesis", icon: Shield },
    { label: "Disease Guide", path: "/diseases", icon: Eye },
    { label: "Architecture", path: "/architecture", icon: Info },
  ];

  return (
    <div className="flex flex-col min-h-screen bg-background text-foreground font-sans">
      {/* Header */}
      <header className="sticky top-0 z-50 w-full border-b bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60">
        <div className="container flex h-16 items-center justify-between">
          <Link to="/" className="flex items-center gap-2 font-bold text-2xl text-primary tracking-tight">
            <div className="bg-primary p-1.5 rounded-lg">
              <Eye className="h-6 w-6 text-primary-foreground" />
            </div>
            <span>Retina<span className="text-accent">Vision</span> AI</span>
          </Link>

          <nav className="hidden md:flex gap-8 items-center">
            {navItems.map((item) => (
              <Link
                key={item.path}
                to={item.path}
                className={cn(
                  "text-sm font-medium transition-colors hover:text-primary",
                  location.pathname === item.path ? "text-primary border-b-2 border-primary pb-1" : "text-muted-foreground"
                )}
              >
                {item.label}
              </Link>
            ))}
            <Link
              to="/detect"
              className="bg-primary text-primary-foreground px-5 py-2 rounded-full text-sm font-semibold hover:bg-primary/90 transition-all shadow-md hover:shadow-lg active:scale-95"
            >
              Get Started
            </Link>
          </nav>

          <button className="md:hidden p-2">
            <Activity className="h-6 w-6" />
          </button>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 overflow-x-hidden">
        {children}
      </main>

      {/* Footer */}
      <footer className="border-t bg-slate-50">
        <div className="container py-12 md:py-16">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-12">
            <div className="md:col-span-2 space-y-4">
              <Link to="/" className="flex items-center gap-2 font-bold text-xl text-primary">
                <Eye className="h-6 w-6" />
                <span>RetinaVision AI</span>
              </Link>
              <p className="text-muted-foreground max-w-sm leading-relaxed">
                Advanced retinal disease detection utilizing Hybrid CNN Transformers and Style GAN technology. Precision diagnostics for a clearer tomorrow.
              </p>
              <div className="flex gap-4">
                <Shield className="h-5 w-5 text-accent" />
                <span className="text-xs font-medium text-muted-foreground self-center">HIPAA Compliant Data Handling</span>
              </div>
            </div>
            
            <div className="space-y-4">
              <h4 className="font-semibold text-foreground">Technology</h4>
              <ul className="space-y-2 text-sm text-muted-foreground">
                <li className="hover:text-primary cursor-pointer transition-colors">CNN Architecture</li>
                <li className="hover:text-primary cursor-pointer transition-colors">Vision Transformers</li>
                <li className="hover:text-primary cursor-pointer transition-colors">Style GAN Augmentation</li>
                <li className="hover:text-primary cursor-pointer transition-colors">Model Benchmarks</li>
              </ul>
            </div>

            <div className="space-y-4">
              <h4 className="font-semibold text-foreground">Company</h4>
              <ul className="space-y-2 text-sm text-muted-foreground">
                <li className="hover:text-primary cursor-pointer transition-colors">About Us</li>
                <li className="hover:text-primary cursor-pointer transition-colors">Clinical Research</li>
                <li className="hover:text-primary cursor-pointer transition-colors">Privacy Policy</li>
                <li className="hover:text-primary cursor-pointer transition-colors">Contact Support</li>
              </ul>
            </div>
          </div>
          
          <div className="mt-12 pt-8 border-t text-center text-sm text-muted-foreground">
            © {new Date().getFullYear()} RetinaVision AI. All rights reserved. Professional medical analysis system.
          </div>
        </div>
      </footer>
    </div>
  );
}
