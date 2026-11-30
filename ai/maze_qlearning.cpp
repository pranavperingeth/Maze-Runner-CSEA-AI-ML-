// ======================================================================
//  Maze Runner: Q-Learning agent in C++17
//
//  Build:  g++ -O2 -std=c++17 maze_qlearning.cpp -o maze
//  Run:    ./maze
//
//  What it does
//    1. Builds a grid maze (walls '#', pits 'X', start 'S', goal 'G').
//    2. Shows a random agent (BEFORE training).
//    3. Trains a Q-learning agent with epsilon-greedy exploration.
//    4. Shows the trained agent (AFTER training) + the learned policy.
//    5. Runs experiments (hyperparameters + reward structures), 5 seeds
//       each, prints a comparison table and writes CSV files to results/
//       (plot them with plot_results.py).
// ======================================================================
#include <bits/stdc++.h>
#include <filesystem>
using namespace std;

// Q-table: one row per state, 4 columns (one Q-value per action).
using QTable = vector<array<double, 4>>;

// 4 actions: 0 = up, 1 = down, 2 = left, 3 = right
const int  DR[4]    = {-1, 1, 0, 0};   // change in row for each action
const int  DC[4]    = {0, 0, -1, 1};   // change in column for each action
const char ARROW[4] = {'^', 'v', '<', '>'};

// ---------------------------------------------------------------- config
struct Rewards {
    double goal = 100.0;   // reaching the target (episode ends)
    double step = -1.0;    // every normal move (pushes for short paths)
    double wall = -10.0;   // bumping into a wall or the border (agent stays)
    double pit  = -50.0;   // falling into a pit (episode ends)
};

struct Hyper {
    double alpha    = 0.1;     // learning rate: how far to move toward the target
    double gamma    = 0.95;    // discount factor: how much future rewards count
    double epsStart = 1.0;     // initial exploration probability
    double epsMin   = 0.05;    // exploration never drops below this
    double epsDecay = 0.995;   // eps *= epsDecay after every episode
    int episodes    = 3000;
    int maxSteps    = 100;     // step limit per episode (stops endless wandering)
};

// The maze:  # wall   X pit   S start   G goal   . free cell
const vector<string> LAYOUT = {
    "S..#....",
    ".#.#.##.",
    ".#...#X.",
    ".####.#.",
    "...X..#G"
};

// ---------------------------------------------------------- environment
struct StepResult {
    int  state;        // new state number
    double reward;
    bool terminated;   // episode ended for real (goal or pit)
    bool truncated;    // episode cut off by the step limit
    bool success;      // reached the goal
};

class Maze {
public:
    vector<string> grid;
    int rows, cols;
    int startR = 0, startC = 0;   // start position
    int r = 0, c = 0;             // current agent position
    int steps = 0;                // steps taken in this episode
    int maxSteps;
    Rewards rw;

    Maze(const vector<string>& layout, const Rewards& rewards, int maxStepsArg)
        : grid(layout), maxSteps(maxStepsArg), rw(rewards) {
        rows = (int)grid.size();
        cols = (int)grid[0].size();
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                if (grid[i][j] == 'S') { startR = i; startC = j; }
    }

    int numStates() const { return rows * cols; }
    int state() const { return r * cols + c; }   // (row, col) -> single number

    int reset() {
        r = startR; c = startC; steps = 0;
        return state();
    }

    StepResult step(int a) {
        steps++;
        int nr = r + DR[a], nc = c + DC[a];       // where we WOULD land
        bool outside = (nr < 0 || nr >= rows || nc < 0 || nc >= cols);

        double reward;
        bool terminated = false, success = false;
        if (outside || grid[nr][nc] == '#') {     // blocked: stay in place
            reward = rw.wall;
        } else {
            r = nr; c = nc;                       // move is allowed
            if (grid[r][c] == 'G')      { reward = rw.goal; terminated = true; success = true; }
            else if (grid[r][c] == 'X') { reward = rw.pit;  terminated = true; }
            else                        { reward = rw.step; }
        }
        bool truncated = !terminated && steps >= maxSteps;
        return {state(), reward, terminated, truncated, success};
    }
};

// Length of the best possible path (BFS, treating walls and pits as blocked).
// Used only to judge how close the agent gets to optimal.
int shortestPath(const Maze& m) {
    vector<vector<int>> dist(m.rows, vector<int>(m.cols, -1));
    queue<pair<int, int>> q;
    dist[m.startR][m.startC] = 0;
    q.push({m.startR, m.startC});
    while (!q.empty()) {
        auto [r, c] = q.front(); q.pop();
        if (m.grid[r][c] == 'G') return dist[r][c];
        for (int a = 0; a < 4; a++) {
            int nr = r + DR[a], nc = c + DC[a];
            if (nr < 0 || nr >= m.rows || nc < 0 || nc >= m.cols) continue;
            if (m.grid[nr][nc] == '#' || m.grid[nr][nc] == 'X') continue;
            if (dist[nr][nc] != -1) continue;
            dist[nr][nc] = dist[r][c] + 1;
            q.push({nr, nc});
        }
    }
    return -1;
}

// ---------------------------------------------------------------- agent
// Best action for a state; ties (e.g. all zeros at the start) broken randomly.
int greedyAction(const array<double, 4>& q, mt19937& rng) {
    double best = *max_element(q.begin(), q.end());
    int ties[4], n = 0;
    for (int a = 0; a < 4; a++)
        if (q[a] == best) ties[n++] = a;
    return ties[rng() % n];
}

// Epsilon-greedy: explore with probability eps, otherwise exploit.
int chooseAction(const array<double, 4>& q, double eps, mt19937& rng) {
    uniform_real_distribution<double> U(0.0, 1.0);
    if (U(rng) < eps) return (int)(rng() % 4);    // explore: random action
    return greedyAction(q, rng);                  // exploit: best known action
}

struct TrainLog {
    vector<double> reward;    // total reward of each episode
    vector<int>    steps;     // steps of each episode
    vector<int>    success;   // 1 if the goal was reached
};

void train(Maze& env, const Hyper& h, QTable& Q, mt19937& rng, TrainLog& log) {
    double eps = h.epsStart;
    for (int ep = 0; ep < h.episodes; ep++) {
        int s = env.reset();
        double total = 0;
        bool done = false, success = false;

        while (!done) {
            int a = chooseAction(Q[s], eps, rng);
            StepResult res = env.step(a);

            // ---- the Q-learning update ----
            // target = reward + gamma * (value of the best action in next state)
            // At a real ending (goal/pit) there is no future, so target = reward.
            double bestNext = *max_element(Q[res.state].begin(), Q[res.state].end());
            double target   = res.terminated ? res.reward
                                             : res.reward + h.gamma * bestNext;
            double tdError  = target - Q[s][a];   // how wrong the old estimate was
            Q[s][a] += h.alpha * tdError;         // nudge the estimate

            s = res.state;
            total += res.reward;
            success = res.success;
            done = res.terminated || res.truncated;
        }
        eps = max(h.epsMin, eps * h.epsDecay);    // explore less over time

        log.reward.push_back(total);
        log.steps.push_back(env.steps);
        log.success.push_back(success ? 1 : 0);
    }
}

// ------------------------------------------------------------- evaluation
struct Rollout {
    bool success = false;
    int steps = 0;
    double totalReward = 0;
    vector<pair<int, int>> path;
};

// Play one episode with the given exploration rate (1.0 = random, 0.0 = greedy).
Rollout rollout(Maze& env, const QTable& Q, double eps, mt19937& rng) {
    Rollout out;
    int s = env.reset();
    out.path.push_back({env.r, env.c});
    bool done = false;
    while (!done) {
        int a = chooseAction(Q[s], eps, rng);
        StepResult res = env.step(a);
        out.path.push_back({env.r, env.c});
        out.totalReward += res.reward;
        out.success = res.success;
        s = res.state;
        done = res.terminated || res.truncated;
    }
    out.steps = env.steps;
    return out;
}

// -------------------------------------------------------------- printing
void printPath(const Maze& env, const Rollout& ro, const string& title) {
    vector<string> view = env.grid;
    for (auto& p : ro.path)
        if (view[p.first][p.second] == '.') view[p.first][p.second] = '*';
    printf("\n=== %s ===\n", title.c_str());
    printf("%s | steps: %d | total reward: %.0f\n",
           ro.success ? "REACHED GOAL" : "FAILED", ro.steps, ro.totalReward);
    for (auto& row : view) printf("  %s\n", row.c_str());
}

void printPolicy(const Maze& env, const QTable& Q) {
    printf("\n=== Learned policy (best action per cell) ===\n");
    for (int i = 0; i < env.rows; i++) {
        printf("  ");
        for (int j = 0; j < env.cols; j++) {
            char ch = env.grid[i][j];
            if (ch == '.' || ch == 'S') {
                const auto& q = Q[i * env.cols + j];
                double mx = *max_element(q.begin(), q.end());
                double mn = *min_element(q.begin(), q.end());
                if (mx == mn) { printf("?"); continue; }   // never learned
                printf("%c", ARROW[max_element(q.begin(), q.end()) - q.begin()]);
            } else {
                printf("%c", ch);
            }
        }
        printf("\n");
    }
}

// ---------------------------------------------------------------- metrics
// Average of the last `window` values at each episode (smooths the curve).
vector<double> movingAvg(const vector<double>& v, int window) {
    vector<double> out(v.size());
    double sum = 0;
    for (size_t i = 0; i < v.size(); i++) {
        sum += v[i];
        if ((int)i >= window) sum -= v[i - window];
        out[i] = sum / min<int>(i + 1, window);
    }
    return out;
}

// First episode at which the success rate over a 100-episode window >= 90%.
int episodesTo90(const vector<int>& success) {
    vector<double> s(success.begin(), success.end());
    vector<double> ma = movingAvg(s, 100);
    for (size_t i = 99; i < ma.size(); i++)
        if (ma[i] >= 0.9) return (int)i + 1;
    return -1;                                   // never reached
}

void saveCurves(const string& path, const TrainLog& log) {
    ofstream f(path);
    f << "episode,reward,steps,success\n";
    for (size_t i = 0; i < log.reward.size(); i++)
        f << i + 1 << "," << log.reward[i] << "," << log.steps[i] << ","
          << log.success[i] << "\n";
}

// ------------------------------------------------------------ experiments
struct Experiment {
    string name;
    Rewards rw;
    Hyper h;
};

vector<Experiment> makeExperiments() {
    vector<Experiment> ex;
    auto add = [&](const string& name, Rewards rw, Hyper h) { ex.push_back({name, rw, h}); };

    Rewards R;  Hyper H;                          // baseline values
    add("baseline", R, H);

    for (double a : {0.01, 0.5}) {                // learning rate
        Hyper h = H; h.alpha = a;
        add("alpha_" + to_string(a).substr(0, 4), R, h);
    }
    for (double g : {0.5, 0.8, 0.99}) {           // discount factor
        Hyper h = H; h.gamma = g;
        add("gamma_" + to_string(g).substr(0, 4), R, h);
    }
    for (double d : {0.9, 0.999}) {               // how fast exploration fades
        Hyper h = H; h.epsDecay = d;
        add("epsdecay_" + to_string(d).substr(0, 5), R, h);
    }
    { Rewards r = R; r.step = 0;      add("reward_no_step_penalty", r, H); }
    { Rewards r = R; r.step = -5;     add("reward_big_step_penalty", r, H); }
    { Rewards r = R; r.wall = 0;      add("reward_no_wall_penalty", r, H); }
    { Rewards r = R; r.goal = 10;     add("reward_small_goal", r, H); }
    { Rewards r = R; r.pit = -200;    add("reward_deadly_pit", r, H); }
    return ex;
}

void runExperiments(int optimal) {
    filesystem::create_directories("results");
    const int SEEDS = 5;
    vector<Experiment> ex = makeExperiments();

    printf("\n=== Experiments (%d seeds each, optimal path = %d steps) ===\n", SEEDS, optimal);
    printf("%-26s %10s %10s %12s %12s\n",
           "name", "train_succ", "greedy_ok", "greedy_steps", "eps_to_90%");

    ofstream summary("results/summary.csv");
    summary << "name,train_success_last100,greedy_success,greedy_steps,episodes_to_90\n";

    for (auto& e : ex) {
        double trainSucc = 0, greedyOk = 0, greedySteps = 0, to90 = 0;
        int nSteps = 0, nTo90 = 0;

        for (int seed = 0; seed < SEEDS; seed++) {
            Maze env(LAYOUT, e.rw, e.h.maxSteps);
            QTable Q(env.numStates());
            for (auto& q : Q) q.fill(0.0);
            mt19937 rng(1000 + seed);
            TrainLog log;
            train(env, e.h, Q, rng, log);

            int n = (int)log.success.size(), cnt = 0;
            for (int i = n - 100; i < n; i++) cnt += log.success[i];
            trainSucc += cnt / 100.0;

            Rollout ro = rollout(env, Q, 0.0, rng);    // greedy test run
            if (ro.success) { greedyOk += 1; greedySteps += ro.steps; nSteps++; }

            int t = episodesTo90(log.success);
            if (t > 0) { to90 += t; nTo90++; }

            if (seed == 0) saveCurves("results/" + e.name + ".csv", log);
        }
        trainSucc /= SEEDS;  greedyOk /= SEEDS;
        double avgSteps = nSteps ? greedySteps / nSteps : -1;
        double avg90    = nTo90  ? to90 / nTo90 : -1;

        printf("%-26s %10.2f %10.2f %12.1f %12.0f\n",
               e.name.c_str(), trainSucc, greedyOk, avgSteps, avg90);
        summary << e.name << "," << trainSucc << "," << greedyOk << ","
                << avgSteps << "," << avg90 << "\n";
    }
    printf("\n(-1 means: never succeeded / never reached 90%%)\n");
    printf("Curves saved in results/ -> run: python3 plot_results.py\n");
}

// ------------------------------------------------------------------ main
int main() {
    Rewards rw;
    Hyper h;
    Maze env(LAYOUT, rw, h.maxSteps);
    mt19937 rng(42);

    int optimal = shortestPath(env);
    printf("Maze %dx%d, optimal path = %d steps\n", env.rows, env.cols, optimal);

    QTable Q(env.numStates());
    for (auto& q : Q) q.fill(0.0);

    // 1) BEFORE training: untrained agent = random moves.
    //    One lucky run proves nothing, so measure over 1000 episodes and
    //    display the first failed run as a typical example.
    const int N_BEFORE = 1000;
    int randomWins = 0;
    Rollout example;
    bool haveFail = false;
    for (int i = 0; i < N_BEFORE; i++) {
        Rollout ro = rollout(env, Q, 1.0, rng);
        if (ro.success) randomWins++;
        else if (!haveFail) { example = ro; haveFail = true; }
    }
    printf("Random agent reached the goal in %d / %d episodes (%.1f%%)\n",
           randomWins, N_BEFORE, 100.0 * randomWins / N_BEFORE);
    if (!haveFail) example = rollout(env, Q, 1.0, rng);
    printPath(env, example, "BEFORE training (random agent, typical run)");

    // 2) Train
    TrainLog log;
    train(env, h, Q, rng, log);
    filesystem::create_directories("results");
    saveCurves("results/main_run.csv", log);

    int n = (int)log.success.size(), cnt = 0;
    for (int i = n - 100; i < n; i++) cnt += log.success[i];
    printf("\nTrained %d episodes. Success rate (last 100): %.2f\n", h.episodes, cnt / 100.0);

    // 3) AFTER training: purely greedy agent
    printPath(env, rollout(env, Q, 0.0, rng), "AFTER training (greedy agent)");
    printPolicy(env, Q);

    // 4) Experiments
    runExperiments(optimal);
    return 0;
}
