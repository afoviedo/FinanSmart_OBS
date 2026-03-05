/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        finansmart: {
          blue: "#073B61",
          green: "#1E7A46",
          lime: "#A3D97A",
          graphite: "#222831",
          sand: "#F5F1E8",
          riskred: "#C0392B",
        },
      },
      fontFamily: {
        poppins: ["Poppins", "sans-serif"],
        inter: ["Inter", "sans-serif"],
      },
      borderRadius: {
        card: "16px",
      },
      boxShadow: {
        card: "0 10px 20px rgba(0,0,0,0.08)",
      },
    },
  },
  plugins: [],
};

