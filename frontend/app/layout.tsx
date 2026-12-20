import type { Metadata } from "next";
import { Lexend, Monoton, Righteous } from "next/font/google";
import "./globals.css";

const title = Monoton({
  variable: "--font-title",
  weight: "400",
  subsets: ["latin"],
});

const display = Righteous({
  variable: "--font-display",
  weight: "400",
  subsets: ["latin"],
});

const body = Lexend({
  variable: "--font-body",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "Dance Judge Sim",
  description: "Upload a dance video and get it scored against the beat.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${title.variable} ${display.variable} ${body.variable} h-full antialiased`}
    >
      <body>{children}</body>
    </html>
  );
}
