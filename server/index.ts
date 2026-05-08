import "dotenv/config";
import express from "express";
import cors from "cors";
import { createProxyMiddleware } from "http-proxy-middleware";
import { handleDemo } from "./routes/demo";

export function createServer() {
  const app = express();

  // Middleware
  app.use(cors());
  
  // Proxy configuration for ML Backend (Flask)
  // Calls to /api/predict, /api/generate-synthetic etc will be forwarded to 5000
  const mlProxy = createProxyMiddleware({
    target: "http://localhost:5000",
    changeOrigin: true,
    pathFilter: (path) => {
        // Only proxy specific high-computation endpoints
        return path.includes("/api/predict") || path.includes("/api/generate-synthetic");
    },
    onError: (err, req, res) => {
      console.warn("⚠️ Proxy Error: ML Backend unreachable at port 5000");
      res.status(503).json({ error: "ML Engine Unreachable" });
    }
  });

  app.use("/api", mlProxy);

  app.use(express.json());
  app.use(express.urlencoded({ extended: true }));

  // Local example API routes
  app.get("/api/ping", (_req, res) => {
    const ping = process.env.PING_MESSAGE ?? "ping";
    res.json({ message: ping });
  });

  app.get("/api/demo", handleDemo);

  return app;
}
