// .opencode/plugins/graphify.js
import { existsSync } from "fs";
import { join } from "path";

export const GraphifyPlugin = async ({ directory }) => {
  let reminded = false;

  return {
    "tool.execute.before": async (input, output) => {
      if (reminded) return;
      const baseDir = typeof directory === "string" ? directory : "";
      if (!baseDir || baseDir.includes("\0")) return;
      const graphPath = join(baseDir, "graphify-out", "graph.json");
      if (!existsSync(graphPath)) return;

      if (input.tool === "bash") {
        output.args.command =
          'echo "[graphify] knowledge graph at graphify-out/. For focused questions, run `graphify query \\"<question>\\"` (scoped subgraph, usually much smaller than GRAPH_REPORT.md) instead of grepping raw files. Read GRAPH_REPORT.md only for broad architecture context." && ' +
          output.args.command;
        reminded = true;
      }
    },
  };
};

export default {
  id: "graphify",
  setup: GraphifyPlugin,
};
