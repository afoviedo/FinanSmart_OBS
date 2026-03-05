import { NavLink, Outlet } from "react-router-dom";
import { useTheme } from "../context/ThemeContext";
import { useAuth } from "../hooks/useAuth";
import Button from "./Button";

const navItems = [
  { to: "/dashboard", label: "Dashboard" },
  { to: "/applications", label: "Solicitudes" },
  { to: "/rules", label: "Reglas" },
];

const Layout = () => {
  const { logout } = useAuth();
  const { theme, toggleTheme } = useTheme();

  return (
    <div className="min-h-screen flex bg-finansmart-sand dark:bg-[#050915] transition-colors">
      <aside className="w-64 bg-white dark:bg-[#0f1729] shadow-card dark:shadow-[0_20px_35px_rgba(6,11,25,0.6)] text-finansmart-blue dark:text-white">
        <div className="p-6 border-b border-gray-100">
          <p className="text-sm uppercase tracking-widest text-finansmart-green dark:text-[#A3D97A]">FinanSmart S.A.</p>
          <p className="font-poppins text-xl">Smart credit. Smarter decisions.</p>
        </div>
        <nav className="p-6 flex flex-col gap-2 text-finansmart-blue dark:text-white">
          {navItems.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) =>
                `rounded-card px-4 py-2 font-medium transition-colors ${
                  isActive
                    ? "bg-finansmart-blue text-white"
                    : "text-finansmart-blue hover:bg-finansmart-lime/20 dark:text-white dark:hover:bg-[#162142]"
                }`
              }
            >
              {item.label}
            </NavLink>
          ))}
          <div className="flex flex-col gap-2 mt-4">
            <Button variant="secondary" onClick={toggleTheme}>
              Cambiar a {theme === "dark" ? "modo claro" : "modo oscuro"}
            </Button>
            <Button variant="secondary" onClick={logout}>
              Cerrar sesión
            </Button>
          </div>
        </nav>
      </aside>
      <main className="flex-1 p-8 bg-white dark:bg-[#050915] text-finansmart-blue dark:text-[#f3f4f6] transition-colors">
        <Outlet />
      </main>
    </div>
  );
};

export default Layout;
