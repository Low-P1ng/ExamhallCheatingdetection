/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        surface: {
          800: "#1e293b",
          900: "#0f172a",
          950: "#020617",
        },
        alert: {
          red: "#dc2626",
          yellow: "#ca8a04",
        },
      },
    },
  },
  plugins: [],
};
