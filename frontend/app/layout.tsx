import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "District Grievance Support",
  description: "Prepare and securely track a district grievance.",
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
