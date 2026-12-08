/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        apu: {
          cyan: "#22d3ee",
          ice: "#7dd3fc",
          night: "#020617",
        },
      },
      boxShadow: {
        panel: "0 8px 32px rgba(2, 6, 23, 0.65)",
      },
    },
  },
  plugins: [],
};
