import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "QuillSum — Lightweight Multimodal Video Summarizer",
  description:
    "Transcript-first YouTube & local video summarizer with on-demand in-memory RapidOCR and Gemini 3.8 Flash.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased selection:bg-indigo-500/30">
        {children}
      </body>
    </html>
  );
}
