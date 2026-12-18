"""Generate an instrumented copy, preserving the reference source and binary."""
from pathlib import Path
import argparse
import hashlib
import subprocess
import shutil
import os

parser = argparse.ArgumentParser()
parser.add_argument('out', type=Path)
a = parser.parse_args()
src = Path('其他版本ai/ant-war2-magica-v3/main.cpp')
text = src.read_text(encoding='utf-8-sig')
print('source sha256', hashlib.sha256(src.read_bytes()).hexdigest(), flush=True)
a.out.mkdir(parents=True,exist_ok=True)


def inject(anchor, before='', after=''):
    global text
    if text.count(anchor) != 1:
        raise ValueError((anchor, text.count(anchor)))
    text = text.replace(anchor, before + anchor + after)


inject('EnvStepResult Env::StepRound() {',before=r'''
namespace overlap_probe {
inline std::ofstream out;
inline bool active = false;
inline std::string rounds;
inline int root;
inline void flush_sim(int i) {
    out << "{\"root\":" << root << ",\"sim\":" << i << ",\"rounds\":[" << rounds << "]}\n";
}
inline void start(int seed, int player, int t) {
    if (!out.is_open()) {
        const char* dir = std::getenv("MAGICA_OVERLAP_DIR");
        if (!dir) std::abort();
        out.open(std::string(dir) + "/" + std::to_string(seed) + "_" + std::to_string(player) + ".jsonl");
        if (!out) std::abort();
    }
    root = t;
    rounds.clear();
    flush_sim(-1);
}
struct ReplayScope {
    ReplayScope() { active = true; }
    ~ReplayScope() { active = false; }
};
}
''')
inject('    const EnvRoundFactSnapshot before_step = CaptureRoundFactSnapshot(game_, self_player_);',before=r'''
    if (overlap_probe::active) {
        auto& line = overlap_probe::rounds;
        if (!line.empty()) line += ",";
        line += "[";
        for (int p=0; p<2; ++p) {
            line += p == 0 ? "[" : ",[";
            bool first = true;
            for (const auto& op : CollectDraftOperations(game_,p)) {
                if (!first) line += ",";
                first = false;
                line += "[" + std::to_string(int(op.type)) + "," + std::to_string(op.arg0) + "," + std::to_string(op.arg1) + "]";
            }
            line += "]";
        }
        line += "]";
    }
''')
inject('    const magica::MagicaSearchResult result = mcts_.Search(request);',
       before='    magica::overlap_probe::start(state.Seed(),state.SelfPlayer(),state.RoundIndex());\n',
       after='\n    magica::overlap_probe::out.flush();')
inject('        Env simulation_env = root_env_.Clone();',before='        overlap_probe::rounds.clear();\n')
inject('bool MagicaMcts::ReplayEdge(int parent_index, int child_index, Env& env) const {',
       after='\n    overlap_probe::ReplayScope replay_scope;')
inject('        BackupValue(path, path_length, leaf_root_value);',after='\n        overlap_probe::flush_sim(simulation_index);')
cpp = a.out/'magica_overlap.cpp'
cpp.write_text(text, encoding='utf8')
for f in src.parent.glob('*.dll'):
    shutil.copyfile(f,a.out/f.name)
env = dict(os.environ, TMP=str(a.out), TEMP=str(a.out), TMPDIR=str(a.out))
subprocess.run(['g++','-save-temps=obj','-std=c++17','-O0','-finput-charset=UTF-8',str(cpp),'-o',str(a.out/'magica_overlap.exe')],check=True,env=env)

