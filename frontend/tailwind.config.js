/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        shell: "#090c14",
        panel: "#0f1422",
        elev: "#151b2e",
        line: "#1f2940",
        accent: "#7c5cff",
        cyanx: "#22d3ee",
      },
    },
  },
  plugins: [],
};
