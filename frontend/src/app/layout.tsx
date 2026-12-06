import type { Metadata } from "next";
import { Inter } from "next/font/google";
import "./globals.css";
import { Providers } from "./providers";

const inter = Inter({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-inter",
});

export const metadata: Metadata = {
  title: "Alpine Explorer 2.0 | Geospatial Terrain & Suitability Platform",
  description:
    "Georeferenced mountain terrain intelligence, satellite scene registry, and explainable AHP travel suitability platform.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={inter.variable}>
      <body className="font-sans bg-alpine-bg text-slate-200 antialiased">
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
