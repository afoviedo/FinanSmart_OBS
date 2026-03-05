import { PropsWithChildren } from "react";

type CardProps = PropsWithChildren<{
  title?: string;
  subtitle?: string;
}>;

const Card = ({ title, subtitle, children }: CardProps) => (
  <div className="bg-white rounded-card shadow-card p-6">
    {title && <h3 className="font-poppins text-lg text-finansmart-blue">{title}</h3>}
    {subtitle && <p className="text-sm text-gray-500">{subtitle}</p>}
    {children}
  </div>
);

export default Card;
