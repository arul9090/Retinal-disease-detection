import { PredictionResult } from "./modelService";

export interface SynthesisResult {
  image: string; // base64
  timestamp: string;
}

class SynthesisService {
  private isSimulatedMode = false;

  constructor() {
    // Check if we should be in simulated mode (e.g., if backend is slow/missing)
    // For now, we'll allow the API to try first, but have a fallback generator
  }

  /**
   * Generate synthetic retinal images
   */
  async generateSynthetic(count: number = 1): Promise<SynthesisResult[]> {
    console.log(`🎨 Requesting ${count} synthetic images...`);

    try {
      const response = await fetch('/api/generate-synthetic', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ count })
      });

      if (!response.ok) {
        throw new Error('API Unavailable');
      }

      const data = await response.json();
      return data.images.map((img: string) => ({
        image: `data:image/png;base64,${img}`,
        timestamp: data.timestamp
      }));

    } catch (error) {
      console.warn('⚠️ StyleGAN API failed or unreachable. Switching to SIMULATED SYNTHESIS.', error);
      this.isSimulatedMode = true;
      return this.generateSimulated(count);
    }
  }

  /**
   * Simulated generation using high-quality base64 retinal images
   * Ensuring the UI works even without an internet connection or backend.
   */
  private async generateSimulated(count: number): Promise<SynthesisResult[]> {
    console.log('⚠️ Backend synthesis unavailable. Showing fallback placeholder images.');

    await new Promise(resolve => setTimeout(resolve, 1000));

    const placeholder = 'data:image/svg+xml;base64,' + btoa(`<?xml version="1.0" encoding="UTF-8"?>
      <svg xmlns="http://www.w3.org/2000/svg" width="512" height="512">
        <rect width="100%" height="100%" fill="#0f172a"/>
        <text x="50%" y="45%" dominant-baseline="middle" text-anchor="middle" fill="#cbd5e1" font-size="26">Synthesis API Unavailable</text>
        <text x="50%" y="55%" dominant-baseline="middle" text-anchor="middle" fill="#94a3b8" font-size="18">Please start the backend server</text>
      </svg>`);

    return Array.from({ length: count }).map(() => ({
      image: placeholder,
      timestamp: new Date().toISOString(),
    }));
  }

  isSimulated(): boolean {
    return this.isSimulatedMode;
  }
}

export const synthesisService = new SynthesisService();
