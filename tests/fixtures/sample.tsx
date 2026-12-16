export function Greeting(props: { name: string }) {
  return <h1>Hello {props.name}</h1>;
}

export const Button = ({ label }: { label: string }) => <button>{label}</button>;
