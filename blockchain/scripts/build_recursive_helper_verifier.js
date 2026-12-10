const fs = require("fs");
const os = require("os");
const path = require("path");
const cp = require("child_process");

function getArg(name, defaultValue) {
  const idx = process.argv.indexOf(name);
  if (idx === -1) return defaultValue;
  const val = process.argv[idx + 1];
  if (!val || val.startsWith("--")) return defaultValue;
  return val;
}

function getEnvOrArg(name, envKey, defaultValue) {
  const argVal = getArg(name, undefined);
  if (argVal !== undefined) return argVal;
  const envVal = process.env[envKey];
  return envVal && String(envVal).trim() ? String(envVal).trim() : defaultValue;
}

function resolveExisting(...candidates) {
  for (const candidate of candidates) {
    if (candidate && fs.existsSync(candidate)) return candidate;
  }
  return null;
}

function extractAssemblyBody(solText) {
  const m = solText.match(/assembly\s*\("memory-safe"\)\s*\{([\s\S]*)\n\s*\}\n\s*\}\n?\s*$/);
  if (!m) {
    throw new Error("未找到 fallback assembly(\"memory-safe\") 代码块");
  }
  return m[1];
}

function stripTrailingStandaloneBrace(lines) {
  const balances = [];
  let bal = 0;
  for (const line of lines) {
    bal += (line.match(/\{/g) || []).length;
    bal -= (line.match(/\}/g) || []).length;
    balances.push(bal);
  }
  if (balances[balances.length - 1] < 0) {
    for (let i = lines.length - 1; i >= 0; i--) {
      if (lines[i].trim() === "}") {
        lines.splice(i, 1);
        break;
      }
    }
  }
}

function transformAssemblyToHelperYul(asmBody) {
  let body = asmBody;
  body = body.replace(
    /\n\s*\/\/ Enforce that Solidity memory layout is respected[\s\S]*?revert\(0,\s*0\)\n\s*\}\n/,
    "\n"
  );
  body = body.replace(
    /\n\s*\/\/ Diagnostic failure code used by[\s\S]*?\n\s*let failure := 0\s*\n/,
    "\n"
  );
  body = body.replace(
    /\n\s*\/\/ Revert if anything fails[\s\S]*?mstore\(0,\s*failure\)\s*\n\s*revert\(0,\s*0x20\)\s*\n\s*\}\n/,
    "\n            if iszero(success) { revert(0, 0) }\n"
  );
  body = body.replace(
    /\n\s*\/\/ Return empty bytes on success\s*\n\s*return\(0,\s*0\)/,
    "\n            return(0, 0)"
  );

  const lines = body.split("\n");
  const out = [];
  let ecAddReplaced = 0;
  let ecMulReplaced = 0;

  function parseMstore(line) {
    const m = line.trim().match(/^mstore\((0x[0-9a-fA-F]+|\d+),\s*(.+)\)$/);
    return m ? { dst: m[1], expr: m[2] } : null;
  }

  let i = 0;
  while (i < lines.length) {
    if (i + 3 < lines.length) {
      const a = parseMstore(lines[i]);
      const b = parseMstore(lines[i + 1]);
      const c = parseMstore(lines[i + 2]);
      const d = lines[i + 3].trim();
      if (
        a &&
        b &&
        c &&
        new RegExp(
          `^success := and\\(eq\\(staticcall\\(gas\\(\\), 0x7, ${a.dst}, 0x60, ${a.dst}, 0x40\\), 1\\), success\\)$`
        ).test(d)
      ) {
        const base = Number(a.dst);
        if (Number(b.dst) === base + 0x20 && Number(c.dst) === base + 0x40) {
          out.push(
            `            success := and(ecMul(${a.dst}, ${a.expr}, ${b.expr}, ${c.expr}), success)`
          );
          ecMulReplaced += 1;
          i += 4;
          continue;
        }
      }
    }

    if (i + 4 < lines.length) {
      const a = parseMstore(lines[i]);
      const b = parseMstore(lines[i + 1]);
      const c = parseMstore(lines[i + 2]);
      const d = parseMstore(lines[i + 3]);
      const e = lines[i + 4].trim();
      if (
        a &&
        b &&
        c &&
        d &&
        new RegExp(
          `^success := and\\(eq\\(staticcall\\(gas\\(\\), 0x6, ${a.dst}, 0x80, ${a.dst}, 0x40\\), 1\\), success\\)$`
        ).test(e)
      ) {
        const base = Number(a.dst);
        if (
          Number(b.dst) === base + 0x20 &&
          Number(c.dst) === base + 0x40 &&
          Number(d.dst) === base + 0x60
        ) {
          out.push(
            `            success := and(ecAdd(${a.dst}, ${a.expr}, ${b.expr}, ${c.expr}, ${d.expr}), success)`
          );
          ecAddReplaced += 1;
          i += 5;
          continue;
        }
      }
    }

    out.push(lines[i]);
    i += 1;
  }

  const helperFuncs = `
            function ecAdd(dst, ax, ay, bx, by) -> ok {
                mstore(dst, ax)
                mstore(add(dst, 0x20), ay)
                mstore(add(dst, 0x40), bx)
                mstore(add(dst, 0x60), by)
                ok := eq(staticcall(gas(), 0x6, dst, 0x80, dst, 0x40), 1)
            }
            function ecMul(dst, x, y, s) -> ok {
                mstore(dst, x)
                mstore(add(dst, 0x20), y)
                mstore(add(dst, 0x40), s)
                ok := eq(staticcall(gas(), 0x7, dst, 0x60, dst, 0x40), 1)
            }
`;

  const firstMstoreIdx = out.findIndex((line) => line.includes("mstore(0xa0"));
  if (firstMstoreIdx === -1) {
    throw new Error("未找到 verifier 主体起始 mstore，无法插入 helper 函数");
  }
  out.splice(firstMstoreIdx, 0, helperFuncs);
  stripTrailingStandaloneBrace(out);

  const yul = [
    'object "Verifier" {',
    '  code { datacopy(0, dataoffset("runtime"), datasize("runtime")) return(0, datasize("runtime")) }',
    '  object "runtime" { code {',
    ...out,
    "  }",
    "}",
    "}",
    "",
  ].join("\n");

  return {
    yul,
    stats: {
      ec_add_replaced: ecAddReplaced,
      ec_mul_replaced: ecMulReplaced,
    },
  };
}

function compileYul(yulSource, workdir, optimize) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "proxyzk-yul-"));
  const inJson = path.join(tmpDir, "input.json");
  const outJson = path.join(tmpDir, "output.json");
  const stdJson = {
    language: "Yul",
    sources: {
      "Verifier.yul": { content: yulSource },
    },
    settings: {
      optimizer: optimize
        ? { enabled: true, runs: 1, details: { yul: true } }
        : { enabled: false },
      outputSelection: {
        "*": {
          "*": ["evm.bytecode.object", "evm.deployedBytecode.object"],
        },
      },
    },
  };
  fs.writeFileSync(inJson, JSON.stringify(stdJson));
  const cmd = `npx solcjs --standard-json < "${inJson}" > "${outJson}"`;
  const res = cp.spawnSync("bash", ["-lc", cmd], {
    cwd: workdir,
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  if (res.status !== 0) {
    throw new Error(`solcjs 编译失败:\n${res.stderr || res.stdout}`);
  }
  const rawOut = fs.readFileSync(outJson, "utf8");
  const jsonStart = rawOut.indexOf("{");
  const parsed = JSON.parse(rawOut.slice(jsonStart));
  const errors = parsed.errors || [];
  const fatal = errors.find((e) => e.severity === "error");
  if (fatal) {
    throw new Error(`Yul 编译报错:\n${fatal.formattedMessage || fatal.message}`);
  }
  const contract = parsed.contracts?.["Verifier.yul"]?.Verifier?.evm;
  if (!contract?.bytecode?.object || !contract?.deployedBytecode?.object) {
    throw new Error("Yul 编译输出缺失 bytecode");
  }
  return {
    bytecode: contract.bytecode.object,
    runtime: contract.deployedBytecode.object,
    warnings: errors.filter((e) => e.severity !== "error"),
  };
}

async function main() {
  const repoRoot = path.resolve(__dirname, "..", "..");
  const bundlePath = getEnvOrArg("--bundle", "ONCHAIN_BUNDLE_PATH", "");
  const verifierSolArg = getEnvOrArg("--verifier-sol", "ONCHAIN_VERIFIER_SOL", "");
  const outYul = getEnvOrArg("--out-yul", "ONCHAIN_OUT_YUL", "");
  const outBytecodeJson = getEnvOrArg("--out-bytecode-json", "ONCHAIN_OUT_BYTECODE_JSON", "");
  const outSummaryJson = getEnvOrArg("--out-summary-json", "ONCHAIN_OUT_SUMMARY_JSON", "");
  const optimize = getEnvOrArg("--optimize", "ONCHAIN_YUL_OPTIMIZE", "0") === "1";

  let bundle = null;
  if (bundlePath) {
    bundle = JSON.parse(fs.readFileSync(bundlePath, "utf8"));
  }
  const verifierSolRaw = verifierSolArg || bundle?.verifier_sol;
  if (!verifierSolRaw) {
    throw new Error("缺少 verifier_sol：请传 --verifier-sol 或 --bundle");
  }
  const verifierSolPath = resolveExisting(
    verifierSolRaw,
    path.resolve(process.cwd(), verifierSolRaw),
    bundlePath ? path.resolve(path.dirname(bundlePath), verifierSolRaw) : "",
    path.resolve(repoRoot, verifierSolRaw)
  );
  if (!verifierSolPath) {
    throw new Error(`找不到 verifier_sol: ${verifierSolRaw}`);
  }

  const solText = fs.readFileSync(verifierSolPath, "utf8");
  const asmBody = extractAssemblyBody(solText);
  const { yul, stats } = transformAssemblyToHelperYul(asmBody);
  const compiled = compileYul(yul, path.join(repoRoot, "blockchain"), optimize);

  if (outYul) {
    fs.mkdirSync(path.dirname(outYul), { recursive: true });
    fs.writeFileSync(outYul, yul);
  }
  if (outBytecodeJson) {
    fs.mkdirSync(path.dirname(outBytecodeJson), { recursive: true });
    fs.writeFileSync(
      outBytecodeJson,
      JSON.stringify(
        {
          ok: true,
          source_verifier_sol: verifierSolPath,
          optimize,
          ...stats,
          bytecode: compiled.bytecode,
          runtime: compiled.runtime,
          init_bytes: compiled.bytecode.length / 2,
          runtime_bytes: compiled.runtime.length / 2,
        },
        null,
        2
      )
    );
  }
  const summary = {
    ok: true,
    verifier_sol: verifierSolPath,
    optimize,
    ...stats,
    init_bytes: compiled.bytecode.length / 2,
    runtime_bytes: compiled.runtime.length / 2,
    warnings: compiled.warnings.map((e) => e.formattedMessage || e.message),
  };
  if (outSummaryJson) {
    fs.mkdirSync(path.dirname(outSummaryJson), { recursive: true });
    fs.writeFileSync(outSummaryJson, JSON.stringify(summary, null, 2));
  }
  console.log(JSON.stringify(summary, null, 2));
}

main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
