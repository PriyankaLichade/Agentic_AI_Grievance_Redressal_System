import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AI_Redressable_Intelligence_System",
  description: "Submit and track public grievances with transparent officer review.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
