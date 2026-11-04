import { Link } from "react-router-dom";
import { Empty } from "../components/ui";

export default function NotFound() {
  return (
    <div className="card">
      <Empty title="Page not found" action={<Link to="/" className="btn-primary">Back to overview</Link>}>
        This address doesn't match any page in DQ4ML-Core.
      </Empty>
    </div>
  );
}
