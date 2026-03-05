import { useMemo } from "react";

const TOKEN_KEY = "finansmart_token";

export const useAuth = () => {
  const token = useMemo(() => localStorage.getItem(TOKEN_KEY), []);

  const login = (jwt: string) => {
    localStorage.setItem(TOKEN_KEY, jwt);
    window.location.href = "/dashboard";
  };

  const logout = () => {
    localStorage.removeItem(TOKEN_KEY);
    window.location.href = "/login";
  };

  return {
    token,
    isAuthenticated: Boolean(token),
    login,
    logout,
  };
};
