import { ButtonHTMLAttributes } from "react";

type Props = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "secondary";
};

const variantStyles: Record<NonNullable<Props["variant"]>, string> = {
  primary: "bg-finansmart-blue text-white hover:bg-blue-900",
  secondary: "border border-finansmart-blue text-finansmart-blue hover:bg-finansmart-blue/10",
};

const Button = ({ variant = "primary", className = "", ...rest }: Props) => (
  <button
    className={`rounded-full px-4 py-2 font-semibold transition-colors ${variantStyles[variant]} ${className}`}
    {...rest}
  />
);

export default Button;
