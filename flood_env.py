import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from gymnasium import spaces
from stable_baselines3.common.env_checker import check_env


class FloodSim(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        random_rain=True,
        pump_failures=False,
        sensor_noise=True,
        power_outages=False,
        maintenance=False,
        intensity=0.0
    ):
        super().__init__()

        self.dt = 5 / 60
        self.episode_hours = 120
        self.max_steps = int(self.episode_hours / self.dt)

        self.catchment_area = 20000.0
        self.flood_area = 10000.0
        self.tank_a = 100.0
        self.runoff_coefficient = 0.8

        self.water_h = 2.0
        self.safe_h = 0.8
        self.tankcap = 1000.0
        self.tank_p = 95.0
        self.max_p = 100.0
        self.safe_p = 90.0
        self.water_p = 92.5
        self.pumped_v = 0.0
        self.rainfall = 10.0

        self.lowAct = 100.0
        self.highAct = 200.0
        self.lowPower = 2.0
        self.highPower = 5.0

        self.intensity = intensity
        self.random_rain = random_rain
        self.pump_failures = pump_failures
        self.sensor_noise = sensor_noise
        self.power_outages = power_outages
        self.maintenance = maintenance

        self.pump_failure_steps = np.zeros(4, dtype=np.int32) ##how much steps until failure ends
        self.power_outage_steps = 0 ##how long an outage lasts
        self.maintenance_steps = np.zeros(4, dtype=np.int32)
        self.failed_pumps = np.zeros(4, dtype=bool)

        self.action_space = spaces.Discrete(20)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(15,), dtype=np.float32
        )

        self.reset()

    def _generate_rainfall(self):##to make rainfall somewhat consistent
        times = np.arange(self.max_steps) * self.dt
        rainfall = np.zeros(self.max_steps, dtype=np.float32)

        if self.random_rain:
            storm_count = int(self.np_random.integers(3, 6))##how much peaks are there
            for _ in range(storm_count):
                peak = float(self.np_random.uniform(15.0, 75.0))
                center = float(self.np_random.uniform(3.0, self.episode_hours - 3.0))
                duration = float(self.np_random.uniform(0.8, 4.0))
                rainfall += peak * np.exp(-0.5 * ((times - center) / duration) ** 2)
        else:
            for peak, center, duration in [
                (25.0, 20.0, 3.0),
                (45.0, 55.0, 4.0),
                (30.0, 85.0, 3.5),
            ]:
                rainfall += peak * np.exp(-0.5 * ((times - center) / duration) ** 2)

        return np.clip(rainfall, 0.0, 100.0-self.intensity)

    def _get_observation(self):
        observed_water = self.water_l
        if self.sensor_noise:
            observed_water += float(self.np_random.normal(0.0, 0.05))

        tank_volume = self.tank_l * self.tank_a
        base_obs = np.array([
            np.clip(observed_water / self.water_h, 0.0, 1.0),##sensor reading
            np.clip(self.rainfall / 100.0, 0.0, 1.0),##rainfall
            float(observed_water < self.safe_h),##if below safe threshold
            np.clip(tank_volume / self.tankcap, 0.0, 1.0),##how much of tank is filled
            np.clip(self.tank_p / self.max_p, 0.0, 1.0),##tank purity
            float(self.tank_p > self.safe_p),##if water is clean or dirty
            float(self.water_p/self.max_p)##water outside purity
        ], dtype=np.float32)
        pump_obs = self.pump_state.astype(np.float32) / 4.0
        failed = self.failed_pumps.astype(np.float32)
        return np.concatenate([base_obs, pump_obs, failed]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.time = 0.0 ##time elapsed
        self.step_count = 0
        self.water_l = 0.1
        self.tank_l = 0.0
        self.tank_p = 95.0
        self.pump_state = np.zeros(4, dtype=np.int32)
        self.total_energy = 0.0
        self.rain_profile = self._generate_rainfall()
        self.rainfall = self.intensity+ float(self.rain_profile[0])
        self.water_p = 92.0
        self.pumped_v=0.0
        self.pumped_t=0.0
        self.power_outage_steps = 0
        self.maintenance_steps = np.zeros(4, dtype=np.int32)
        self.failed_pumps = np.zeros(4, dtype=bool)

        info = {
            "rainfall": self.rainfall,
            "time_hours": self.time,
            "total_energy_kwh": self.total_energy,
            "tank_volume_m3": self.tank_l * self.tank_a,
            "tank_purity": self.tank_p,
            "water_level_m": self.water_l,
        }
        return self._get_observation(), info

    def step(self, act):
        if not self.action_space.contains(act):
            raise ValueError(f"Invalid action: {act}")

        pump_num = int(act) // 5
        mode = int(act) % 5
        self.pump_state[pump_num] = mode
        rainfall_used = float(self.rain_profile[min(self.step_count, self.max_steps - 1)])+self.intensity
        self.rainfall = rainfall_used
        rainfall_in = (
            self.runoff_coefficient
            * (self.rainfall / 1000.0)
            * self.catchment_area
            * self.dt
        )
        self.water_l += rainfall_in / self.flood_area

        if self.pump_failures:
            new_failures = (self.np_random.random(4) < 0.0005)
            self.failed_pumps[new_failures] = True

        if self.power_outages and self.power_outage_steps == 0:
            if self.np_random.random() < 0.0002:
                self.power_outage_steps = 2

        if self.maintenance:
            for i in range(4):
                if self.step_count > 0 and self.step_count % int(24 / self.dt) == 0 and i == (self.step_count // int(24 / self.dt) - 1) % 4:
                    self.maintenance_steps[i] = int(1 / self.dt)
                    self.failed_pumps[i] = False

        total_pumped = 0.0
        step_energy = 0.0
        outside_discharged = 0.0
        tank_transferred = 0.0
        dry_water = 0.0
        self.pumped_t = self.pumped_v = 0.0

        for i in range(4):
            pump_mode = int(self.pump_state[i])
            unavailable = (
                self.failed_pumps[i] ##as long it's not failing
                or self.maintenance_steps[i] > 0 ##or not under maintenance
                or self.power_outage_steps > 0 ##and power is on, it will run
            )

            if pump_mode == 0 or unavailable:
                continue

            if pump_mode in (1, 3):
                flow_rate = self.lowAct
                power_kw = self.lowPower
            else:
                flow_rate = self.highAct
                power_kw = self.highPower

            requested_volume = flow_rate * self.dt ##what should be pumped out
            available_flood_volume = max(0.0, self.water_l * self.flood_area) ##what is left to pump
            pumped_volume = min(requested_volume, available_flood_volume)
            if pumped_volume < 0.000001 and pump_mode!= 0:
                dry_water = 1

            ##This prevents the agent from pumping out nonexistent water

            if pump_mode in (3, 4):
                current_tank_volume = self.tank_l * self.tank_a
                remaining_capacity = max(0.0, self.tankcap - current_tank_volume)
                transferred = min(pumped_volume, remaining_capacity)
                pumped_volume = transferred

                ##Once again, to prevent water from disappearing if water tank is full

                if transferred > 0.0:
                    storm_purity = self.water_p
                    new_tank_volume = current_tank_volume + transferred
                    self.tank_p = (
                        current_tank_volume * self.tank_p
                        + transferred * storm_purity
                    ) / new_tank_volume
                    self.tank_l = new_tank_volume / self.tank_a
                    tank_transferred += transferred
                    self.pumped_t += transferred
            else:
                power_kw += 10.0 ##To prevent agent from spamming water to tank even when tank is full
                outside_discharged += pumped_volume

            self.water_l = max(0.0, self.water_l - pumped_volume / self.flood_area)##outside flood update
            self.pumped_v += pumped_volume
            total_pumped += pumped_volume
            step_energy += power_kw * self.dt ##since energy is in kWh

        self.total_energy += step_energy

        self.time += self.dt
        self.step_count += 1

        for i in range(4):
            if self.maintenance_steps[i] > 0:
                self.maintenance_steps[i] -= 1
        if self.power_outage_steps > 0:
            self.power_outage_steps -= 1

        safe_excess = max(0.0,self.water_l - self.safe_h)
        reward = 0.0 - 0.2 * step_energy - 5.0 * safe_excess +(self.pumped_v*0.01) + (self.pumped_t*0.02)*(1-np.clip(((self.tank_a*self.tank_l)/self.tankcap),0.0,1.0))-dry_water*0.5
        if self.tank_p < self.safe_p:
            reward -= (self.safe_p/self.tank_p)*(self.pumped_t*0.05)
        if self.water_l < self.safe_h:
            reward += 1.0
        terminated = bool(self.water_l >= self.water_h)
        truncated = bool(self.step_count >= self.max_steps)
        if terminated:
            reward -= 100.0

        ##update area
        if self.step_count < self.max_steps:
            next_rainfall = float(self.rain_profile[self.step_count])
        else:
            next_rainfall = 0.0
        self.rainfall = next_rainfall+self.intensity
        self.water_p = (8900 + (float(self.np_random.integers(-600,600))))//100


        ## for reward checking sections

        energy_reward = -0.2 * step_energy
        water_penalty = -5.0 * safe_excess
        pump_reward = self.pumped_v * 0.01
        tank_reward = (self.pumped_t * 0.02 * (1 - np.clip((self.tank_a * self.tank_l) / self.tankcap,0.0, 1.0)))
        if self.tank_p<self.safe_p:
          tank_penalty = (self.safe_p/self.tank_p)*(self.pumped_t*0.05)
        else:
          tank_penalty=0
        dry_penalty = -dry_water * 0.5
        if self.water_l<self.safe_h:
          safe_probably = 1.0
        else:
          safe_probably=0.0
        info = {
            "rainfall": rainfall_used,
            "next_rainfall": self.rainfall,
            "time_hours": self.time,
            "pumped_m3": self.pumped_v,
            "outside_discharged_m3": outside_discharged,
            "tank_transferred_m3": tank_transferred,
            "step_energy_kwh": step_energy,
            "total_energy_kwh": self.total_energy,
            "tank_volume_m3": self.tank_l * self.tank_a,
            "tank_purity": self.tank_p,
            "water_level_m": self.water_l,
            "power_outage": self.power_outage_steps > 0,
            "failed_pumps": self.failed_pumps.copy(),
            "energy rewards": energy_reward,
            "water penalty": water_penalty,
            "pump reward": pump_reward,
            "tank reward": tank_reward,
            "tank penalty": tank_penalty,
            "safe?": safe_probably,
            "dry penalty": dry_penalty,
        }

        return self._get_observation(), float(reward), terminated, truncated, info