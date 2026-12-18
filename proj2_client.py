#!/usr/bin/env python3
"""Proj2 student skeleton: one program, one student account.

    python -m pip install requests
    python proj2_client.py --student-id YOUR_STUDENT_ID
    python proj2_client.py --student-id YOUR_STUDENT_ID --week 2

Week 1 is the default. Week 2 opens on 23 October 2026, 00:00 KST.
To test both networks, run the same file in two terminals, one per week.

Edit only the Algorithm class. Each teammate runs their own copy on their own
computer, and teammates may use different algorithms. All teammates must keep
running their programs until the 1,000-round attempt finishes.

For each round, the client calls choose_bid(observation), submits your bid,
waits for all teammates, then calls on_result(result) with your feedback.
The same Algorithm object is reused: store values on self to remember them
between rounds. Login, requests, waiting and retries are handled for you.
"""
import argparse
import time

import requests


# ---------- Your work: edit the methods in this class ----------



class Algorithm:
    """
    V7 - Independent Robust Online Congestion Control

    Based on V5:
      - AIMD baseline
      - Short/long-window pooling
      - Three probe experts
      - Net-gain-aware online learning
      - Risk-aware exploration
      - Confidence-based fallback

    Uses only personal observations and feedback.
    No TDMA, slots, signaling, or coordination.
    """

    # Original AIMD
    DIP_RATIO = 0.50
    STEP = 0.30
    STEP_W2 = 1.0
    ACC_N = 6
    ACC_MAX = 4
    BACKOFF = 1.0
    QT = True
    DOWN = 2.0
    RESET_R = 0.80

    # GOOD / BAD
    PROBE = 3
    PROBE_FRAC = 0.22
    PROBE_OK = 0.90
    SMALL = 2

    MIN_BLOCK = 3
    MAX_BLOCK = 8
    PRE_K = 8

    # Pooling
    SHORT_N = 4
    LONG_N = 16

    # Online probe experts
    PROBE_ARMS = (0.18, 0.22, 0.26)
    BASE_ARM = 1

    # Online learning
    EXPLORE_EVERY = 8
    MIN_ARM_SAMPLES = 4
    REWARD_ALPHA = 0.15

    # V7: require meaningful evidence before
    # switching away from the baseline.
    REWARD_MARGIN = 0.035

    # V7: local congestion risk guard
    RISK_LOSS_THRESHOLD = 0.75
    RISK_GAIN_THRESHOLD = -1.0

    # Trend-based growth constraints
    MIN_STEP_FACTOR = 0.90
    MAX_STEP_FACTOR = 1.08

    def __init__(self):
        from collections import deque

        self.level = 4.0
        self.slow_start = True

        self.mode = "good"
        self.good_k = 0
        self.bad_k = 0
        self.blocky = False

        self.kind = "full"
        self.from_probe = False
        self.streak = 0
        self.full_want = 1

        # Own feedback history
        self.history = deque(maxlen=self.LONG_N)

        # Trend analysis
        self.trend = "unknown"
        self.step_factor = 1.0
        self.unreliable = False

        # Online expert estimates
        self.arm_counts = [0, 0, 0]
        self.arm_rewards = [0.0, 0.0, 0.0]

        self.probe_events = 0
        self.last_probe_arm = None
        self.last_probe_level = None

    # ----------------------------------------
    # 1. Historical feedback pooling
    # ----------------------------------------

    def _pooled_stats(self):
        if not self.history:
            return None

        items = list(self.history)
        short = items[-self.SHORT_N:]

        def avg(values):
            return sum(values) / len(values)

        return {
            "count": len(items),
            "short_ratio": avg(
                [x[0] for x in short]
            ),
            "long_ratio": avg(
                [x[0] for x in items]
            ),
            "short_gain": avg(
                [x[1] for x in short]
            ),
            "long_gain": avg(
                [x[1] for x in items]
            ),
            "short_loss": avg(
                [x[2] for x in short]
            )
        }

    # ----------------------------------------
    # 2. Trend and risk estimation
    # ----------------------------------------

    def _update_trend(self):
        if not self.blocky:
            self.trend = "unknown"
            self.step_factor = 1.0
            self.unreliable = False
            return

        stats = self._pooled_stats()

        if stats is None or stats["count"] < 8:
            self.trend = "unknown"
            self.step_factor = 1.0
            self.unreliable = False
            return

        ratio_gap = (
            stats["short_ratio"]
            - stats["long_ratio"]
        )

        gain_gap = (
            stats["short_gain"]
            - stats["long_gain"]
        )

        if ratio_gap < -0.20 and gain_gap < 0:
            self.trend = "falling"

        elif ratio_gap > 0.15 and gain_gap > 0:
            self.trend = "recovering"

        else:
            self.trend = "stable"

        # V7: avoid risky exploration when
        # personal congestion signals are severe.
        self.unreliable = (
            stats["short_loss"]
            >= self.RISK_LOSS_THRESHOLD
            or (
                stats["short_loss"] >= 0.50
                and stats["short_gain"]
                < self.RISK_GAIN_THRESHOLD
            )
        )

        if self.unreliable:
            self.step_factor = 1.0
            return

        if self.trend == "falling":
            target = 0.92

        elif self.trend == "recovering":
            target = 1.06

        else:
            target = 1.0

        self.step_factor = (
            0.85 * self.step_factor
            + 0.15 * target
        )

        self.step_factor = max(
            self.MIN_STEP_FACTOR,
            min(
                self.MAX_STEP_FACTOR,
                self.step_factor
            )
        )

    # ----------------------------------------
    # 3. Risk-aware probe selection
    # ----------------------------------------

    def _choose_probe_arm(self):
        if not self.blocky or self.unreliable:
            return self.BASE_ARM

        self.probe_events += 1

        # Gather enough samples first.
        under_sampled = [
            i for i in range(len(self.PROBE_ARMS))
            if self.arm_counts[i]
            < self.MIN_ARM_SAMPLES
        ]

        if under_sampled:
            min_count = min(
                self.arm_counts[i]
                for i in under_sampled
            )

            candidates = [
                i for i in under_sampled
                if self.arm_counts[i] == min_count
            ]

            if self.BASE_ARM in candidates:
                return self.BASE_ARM

            return candidates[0]

        # Occasional exploration.
        if (
            self.probe_events
            % self.EXPLORE_EVERY == 0
        ):
            cycle = (
                self.probe_events
                // self.EXPLORE_EVERY
            )

            # Alternate between the two
            # non-baseline probe strategies.
            return 0 if cycle % 2 == 0 else 2

        # Use observed reward estimates.
        best = max(
            range(len(self.PROBE_ARMS)),
            key=lambda i: self.arm_rewards[i]
        )

        # Do not switch based on a tiny
        # estimated improvement.
        baseline = self.arm_rewards[self.BASE_ARM]

        if (
            best != self.BASE_ARM
            and self.arm_rewards[best]
            < baseline + self.REWARD_MARGIN
        ):
            return self.BASE_ARM

        return best

    # ----------------------------------------
    # 4. Net-gain-aware reward learning
    # ----------------------------------------

    def _update_probe_reward(
        self,
        arm,
        reference_level,
        delivered,
        penalty
    ):
        if arm is None:
            return

        # Actual improvement in remaining.
        net_gain = delivered - penalty

        # V7: normalize by the reference level,
        # not by the chosen bid.
        #
        # This avoids automatically rewarding
        # tiny bids simply because they have
        # excellent per-bid efficiency.
        reference = max(1.0, reference_level)

        score = net_gain / reference

        # Keep noisy rewards bounded.
        score = max(
            -1.5,
            min(1.0, score)
        )

        count = self.arm_counts[arm]
        previous = self.arm_rewards[arm]

        if count == 0:
            updated = score

        else:
            updated = (
                (1.0 - self.REWARD_ALPHA) * previous
                + self.REWARD_ALPHA * score
            )

        self.arm_rewards[arm] = updated
        self.arm_counts[arm] += 1

    # ----------------------------------------
    # 5. Bid selection
    # ----------------------------------------

    def choose_bid(self, observation: dict) -> int:
        remaining = observation["player"]["remaining"]

        if remaining <= 0:
            return 0

        self.last_probe_arm = None
        self.last_probe_level = None

        if self.mode == "good":
            self.kind = "full"

            want = max(
                1,
                int(round(self.level))
            )

            self.full_want = want

        elif (
            self.blocky
            and self.bad_k < self.MIN_BLOCK
        ):
            self.kind = "small"
            want = self.SMALL

        elif (
            self.blocky
            and self.bad_k >= self.MAX_BLOCK
        ):
            # Keep V5's original
            # full recovery behavior.
            self.kind = "full"

            want = max(
                1,
                int(round(self.level))
            )

            self.full_want = want

        else:
            self.kind = "probe"

            arm = self._choose_probe_arm()
            self.last_probe_arm = arm
            self.last_probe_level = self.level

            fraction = self.PROBE_ARMS[arm]

            want = max(
                self.PROBE,
                int(round(
                    self.level * fraction
                ))
            )

        return max(
            1,
            min(int(want), remaining)
        )

    # ----------------------------------------
    # 6. State transitions
    # ----------------------------------------

    def _to_good(self, k, from_probe):
        self.mode = "good"
        self.good_k = k
        self.from_probe = from_probe

    def _to_bad(self, k):
        self.mode = "bad"
        self.bad_k = k
        self.good_k = 0

    # ----------------------------------------
    # 7. Feedback processing
    # ----------------------------------------

    def on_result(self, result: dict) -> None:
        bid = result["bid"]

        if bid <= 0:
            return

        delivered = result["delivered"]
        penalty = result["penalty"]

        lost = result["lost"] > 0
        ratio = delivered / bid

        dip = (
            lost
            and ratio < self.DIP_RATIO
        )

        self.history.append((
            ratio,
            delivered - penalty,
            float(lost)
        ))

        if self.kind == "probe":
            self._update_probe_reward(
                self.last_probe_arm,
                self.last_probe_level,
                delivered,
                penalty
            )

        self._update_trend()

        # BAD mode
        if self.mode == "bad":

            if self.kind == "probe":

                if (
                    not lost
                    or ratio >= self.PROBE_OK
                ):
                    self._to_good(1, True)
                    return

                self.blocky = True
                self.bad_k += 1
                return

            if self.kind == "full":

                if not dip:
                    self._to_good(1, True)

                    if lost:
                        self._congestion(
                            delivered,
                            bid
                        )

                    return

                self.bad_k = self.MIN_BLOCK
                return

            self.bad_k += 1
            return

        # GOOD mode
        if dip:

            if (
                self.from_probe
                and self.good_k <= 1
            ):
                if self.blocky:
                    self._to_bad(
                        max(
                            self.MIN_BLOCK,
                            self.bad_k + 1
                        )
                    )
                    return

                self._congestion(delivered, bid)

                self.good_k += 1
                self.from_probe = False
                return

            self._to_bad(1)
            return

        self.from_probe = False

        if lost:
            self.streak = 0
            self._congestion(delivered, bid)

        elif bid >= self.full_want:
            self.streak += 1

            if self.slow_start:
                self.level *= 2

            elif self.blocky:
                self.level += (
                    self.STEP_W2
                    * self.step_factor
                )

            else:
                boost = (
                    2 ** min(
                        self.ACC_MAX,
                        self.streak // self.ACC_N
                    )
                    if self.ACC_N
                    else 1
                )

                self.level += self.STEP * boost

        self.good_k += 1

        if (
            self.blocky
            and self.good_k >= self.PRE_K
        ):
            self._to_bad(0)

    # ----------------------------------------
    # 8. AIMD congestion response
    # ----------------------------------------

    def _congestion(self, delivered, bid):
        if self.slow_start:
            self.slow_start = False

            self.level = max(
                1.0,
                float(delivered),
                bid / 2.0
            )

        elif (
            self.QT
            and not self.blocky
            and delivered / bid >= self.RESET_R
        ):
            self.level = max(
                1.0,
                self.level
                - self.STEP * self.DOWN
            )

        else:
            self.level = max(
                1.0,
                delivered * self.BACKOFF
            )

# ---------- HTTP client: leave the code below unchanged ----------
# You can implement your controller using only the class above.
# This section logs in, submits one bid per round and retrieves your feedback.
# When remaining reaches 0, it skips choose_bid() and submits 0 automatically;
# keep the program running so your team can complete all 1,000 rounds.
def run(base, student_id, password, poll_seconds=0.1, week=1):
    url = base.rstrip("/")
    if not url.endswith("/proj2"):
        url += "/proj2"
    with requests.Session() as http:
        def request(method, path, **kwargs):
            # Select the week on every request; two programs can use the same ID.
            kwargs["params"] = {**kwargs.get("params", {}), "week": week}
            # If a response is lost, retry the exact same request safely.
            while True:
                try:
                    response = http.request(method, url + path, timeout=(3, 10), **kwargs)
                    if response.status_code >= 500:
                        response.raise_for_status()
                    if not response.ok:
                        raise RuntimeError(response.json().get("error", "Request failed."))
                    return response.json()
                except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
                    print(f"[{student_id}] Connection interrupted; retrying.")
                    time.sleep(1)

        request("POST", "/login", json={"student_id": student_id, "password": password})
        state = request("GET", "/api/me")
        if not state["player"]:
            raise RuntimeError("Your student ID has not been assigned to a team.")
        run_id = request("POST", "/api/ready", json={"run_id": state["run_id"]})["run_id"]
        algorithm, seen_round = Algorithm(), 0
        print(f"[{student_id}] Week {week} connected. Waiting for every teammate's own program.")

        def feedback(result):
            nonlocal seen_round
            # Polling/retries can return the same result; process it only once.
            if result["round"] <= seen_round:
                return
            algorithm.on_result(result)
            seen_round = result["round"]
            print(f"[{student_id}] R{seen_round:04d} bid={result['bid']} delivered={result['delivered']} "
                  f"lost={result['lost']} penalty={result['penalty']} left={result['after']}")

        while True:
            state = request("GET", "/api/me", params={"after_round": seen_round})
            if state["run_id"] != run_id:
                raise RuntimeError("Your team prepared another attempt. Restart your program to join it.")
            for result in state["player"]["history"]:
                # Also recover any missed feedback when joining an active run.
                feedback(result)
            if state["phase"] == "aborted":
                raise RuntimeError(state["abort_reason"] + " Restart all teammates' programs to retry.")
            if state["phase"] == "finished":
                print(f"[{student_id}] Week {week} completed. Team standing:", state.get("standing"))
                return state["grade"]
            player = state["player"]
            amount = player["bid"]  # Resume a request already accepted by the server.
            if amount is None:
                amount = 0 if player["remaining"] == 0 else algorithm.choose_bid(state)
            if type(amount) is not int or not 0 <= amount <= player["remaining"]:
                raise ValueError("choose_bid must return an integer from 0 to your remaining data.")
            receipt = request("POST", "/api/bid", json={"run_id": run_id, "round": state["round"], "bid": amount})
            while receipt["status"] == "waiting":
                # Your bid is accepted; wait until every teammate has submitted.
                time.sleep(poll_seconds)
                receipt = request("GET", "/api/result", params={"run_id": run_id, "round": state["round"]})
            feedback(receipt["result"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--student-id", required=True, help="Your own student ID.")
    parser.add_argument("--base-url", default="http://www.toysugang.korea.ac.kr")
    parser.add_argument("--week", type=int, choices=[1, 2], default=1, help="Network to use (default: 1).")
    args = parser.parse_args()
    try:
        run(args.base_url, args.student_id, "YOUR_PASSWORD", week=args.week)
    except KeyboardInterrupt:
        print("Client stopped. Missing requests for 60 seconds will stop your team's attempt.")
    except (RuntimeError, ValueError, requests.RequestException) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
