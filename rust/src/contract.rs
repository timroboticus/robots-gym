//! What the programs here and the practices that train their networks (the training module) must agree on: rates,
//! scales, sizes and the rows that the networks see. `SimConfig.CONTRACT` and `SimConfig.observation_row` give it to
//! Python (ADR 0049).

#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyDict;

/// The humanoid: `walker.rs`.
pub mod humanoid {
    /// How the networks were trained.
    pub const RATE_HZ: f32 = 25.0;
    /// What the actions ask for at 1, within what the designers' policy manages: speed ahead (m/s), turning right
    /// (rad/s) and speed to the right (m/s).
    pub const FULL: [f32; 3] = [0.5, 1.5, 0.5];
    /// The same with `legs.bin`, which was trained by `legs.py`.
    pub const LEGS_FULL: [f32; 3] = [1.0, 1.5, 0.5];
    /// The same with `agility.bin` in a `ninja` world, which was trained by `agility.py`.
    pub const NINJA_FULL: [f32; 3] = [1.5, 1.5, 0.5];
    /// The designers' policy hardly turns on the spot, so it walks at least this fast while turning.
    pub const TURNING_MPS: f32 = 0.35;
    /// A joint's angle from where it starts, for an action of 1: walking and climbing, then getting up, kneeling
    /// and stepping.
    pub const ACTION_RAD: f32 = 0.25;
    pub const GETUP_RAD: f32 = 0.5;
    /// How many rows the networks that move the joints remember.
    pub const FRAMES: usize = 5;
    /// Actions beyond this are for holding the elbows against their stops.
    pub const MOST: f32 = 8.0;
    /// And beyond this for getting up, kneeling and stepping.
    pub const GETUP_MOST: f32 = 6.0;
    /// In the rows: what the gyroscope's numbers are multiplied by when getting up, and joints' speeds always.
    pub const GYRO_SCALE: f32 = 0.25;
    pub const SPEED_SCALE: f32 = 0.05;
    /// Ways of getting up, told as one number each.
    pub const WAYS: usize = 4;
    /// Kneeling: whether to be down (above 0), and where the hand should go from the trunk's origin, ahead, left
    /// and up (m).
    pub const KNEEL_ACTIONS: usize = 4;
    /// Whether to stand still and reach, and to take a step.
    pub const STANCE_ACTIONS: usize = 2;
    /// Whether to keep the camera on a place, and where that is from the trunk's origin, ahead, left and up (m).
    pub const LOOK_ACTIONS: usize = 4;
    /// Width and height of the depth camera's picture.
    pub const DEPTH_PX: (u32, u32) = (32, 18);
    pub const DEPTH_PIXELS: usize = (DEPTH_PX.0 * DEPTH_PX.1) as usize;
    /// On a course, the camera's picture is this much finer. Its middle pixels are those of the smaller one.
    pub const FINER: usize = 3;
    pub const CAMERA_PX: (u32, u32) = (DEPTH_PX.0 * FINER as u32, DEPTH_PX.1 * FINER as u32);
    /// The pilot decides this often, remembers this many rows and sees every other row and column.
    pub const PILOT_HZ: f32 = 5.0;
    pub const PILOT_FRAMES: usize = 3;
    pub const PILOT_PIXELS: usize = DEPTH_PIXELS / 4;
    /// Beside the picture: up, turning, the last wish with that of the head, and the head's angles.
    pub const PILOT_REST: usize = 10;
    pub const PILOT_ROW: usize = PILOT_PIXELS + PILOT_REST;
    /// On a course it also gets where the post is: sine and cosine to the right, distance, time since it saw it,
    /// and whether it ever did, those two over these.
    pub const COURSE_SEEN: usize = 5;
    pub const COURSE_ROW: usize = PILOT_ROW + COURSE_SEEN;
    pub const COURSE_FAR_M: f32 = 5.0;
    pub const COURSE_AGO_S: f32 = 5.0;
    /// Height of its eyes, and what counts as 1 of what the camera sees standing on the floor.
    pub const EYE_M: f32 = 0.82;
    pub const TALL_M: f32 = 0.1;
    /// How far from the floor a point may be to count as floor, at first and then again.
    pub const FLOOR_M: [f32; 2] = [0.12, 0.03];
    /// It climbs by this many pictures, this far apart.
    pub const STAIRS_PICTURES: usize = 4;
    pub const STAIRS_AGO_S: f32 = 0.48;
    /// How fast a program of ours turns the arms when it holds them itself.
    pub const ARM_RAD_S: f32 = 2.0;
    /// A gripper is told to close this much past where its tips meet, so that they press on what they hold.
    pub const SQUEEZE_M: f32 = 0.003;
    /// Arms that hold something in front, for the left arm and then the right, as actions: shoulder pitch, roll,
    /// yaw, elbow pitch and roll. The upper arms hang, the forearms point ahead, and the jaws close across.
    pub const HOLDING: [f32; 10] = [
        0.333, -0.667, 0.0, 0.783, -0.331, -0.333, 0.667, 0.0, -0.783, 0.331,
    ];

    /// A whole-body network moves every joint, the head's and the jaws' too, towards a thing and the place where it
    /// should end. Beside its rows it sees this many moments, the newest first and then [`STAIRS_AGO_S`] apart: of
    /// each the depth picture and, as large, the middle of the finer one, in which a parcel is more than two pixels.
    pub const WHOLE_PICTURES: usize = 2;
    pub const WHOLE_PICTURE: usize = 2 * DEPTH_PIXELS;
    /// In its row beside four numbers for each joint: the thing, its place, the gyroscope and the way down.
    pub const WHOLE_REST: usize = 12;
    /// Its actions move what each joint is told: by this for an action of 1, and it sees no larger action than
    /// that. So a network that answers nothing holds everything where it is.
    pub const WHOLE_STEP_RAD: f32 = 0.1;
    pub const WHOLE_MOST: f32 = 2.0;
    /// A jaw may be told this far past its closed end, so that it presses.
    pub const WHOLE_PRESS_RAD: f32 = 0.3;
    /// A joint of an arm may be told this far past either end, so that its motor can bear a load there.
    pub const WHOLE_ARM_PRESS_RAD: f32 = 0.4;
    /// How far away a whole-body network is told that the thing or its place is, at most (m). Farther than
    /// that it is told the way and this distance: it practises near ones, and a far one made it lunge.
    pub const WHOLE_TOLD_M: f32 = 1.2;
    /// It may bow to the floor: below this the trunk leans so far that it has fallen.
    pub const WHOLE_FALLEN_UP: f32 = 0.3;

    /// Numbers into a whole-body network of a robot with `joints` joints.
    pub const fn whole_inputs(joints: usize) -> usize {
        FRAMES * (WHOLE_REST + 4 * joints) + WHOLE_PICTURES * WHOLE_PICTURE
    }

    /// What a whole-body network remembers of a moment: where the thing is and where it should end, from the
    /// trunk's origin, ahead and left as the trunk is turned but not as it is tilted, and how much higher (m). The
    /// joints are the body's, the head's and the jaws', in that order: their angles and what they are `told`, both
    /// from where they start, and the last action.
    #[allow(clippy::too_many_arguments)]
    pub fn whole_row(
        thing: [f32; 3],
        place: [f32; 3],
        gyro: [f32; 3],
        up: [f32; 3],
        angles: &[f32],
        speeds: &[f32],
        told: &[f32],
        last: &[f32],
    ) -> Vec<f32> {
        let near = |[ahead, left, up]: [f32; 3]| {
            let by = (WHOLE_TOLD_M / ahead.hypot(left).max(1e-6)).min(1.0);
            [ahead * by, left * by, up]
        };
        let mut row = near(thing).to_vec();
        row.extend(near(place));
        row.extend(gyro);
        row.extend(up.map(|u| -u));
        row.extend(angles);
        row.extend(speeds.iter().map(|s| s * SPEED_SCALE));
        row.extend(told);
        row.extend(last.iter().map(|a| a.clamp(-WHOLE_MOST, WHOLE_MOST)));
        row
    }

    /// The middle of the camera's finer picture, as large as the smaller one.
    pub fn middle(picture: &[f32]) -> Vec<f32> {
        let (width, height) = (DEPTH_PX.0 as usize, DEPTH_PX.1 as usize);
        let rows = picture.as_chunks::<{ CAMERA_PX.0 as usize }>().0.iter();
        let rows = rows.skip((CAMERA_PX.1 as usize - height) / 2).take(height);
        let from = (CAMERA_PX.0 as usize - width) / 2;
        rows.flat_map(|row| row[from..from + width].iter().copied())
            .collect()
    }

    /// What getting up, kneeling and stepping remember of a moment.
    pub fn still_row(
        up: [f32; 3],
        gyro: [f32; 3],
        angles: &[f32],
        speeds: &[f32],
        last: &[f32],
    ) -> Vec<f32> {
        let mut row = up.to_vec();
        row.extend(gyro.map(|w| w * GYRO_SCALE));
        row.extend(angles);
        row.extend(speeds.iter().map(|s| s * SPEED_SCALE));
        row.extend(last);
        row
    }

    /// What the networks that correct the walk and climb remember of a moment: the wish ahead, left and turning
    /// left.
    pub fn walk_row(
        wish: [f32; 3],
        gyro: [f32; 3],
        up: [f32; 3],
        angles: &[f32],
        speeds: &[f32],
        last: &[f32],
    ) -> Vec<f32> {
        let mut row = wish.to_vec();
        row.extend(gyro);
        row.extend(up.map(|u| -u));
        row.extend(angles);
        row.extend(speeds.iter().map(|s| s * SPEED_SCALE));
        // Walking leaves far larger ones behind.
        row.extend(last.iter().map(|a| a.clamp(-MOST, MOST)));
        row
    }
}

/// A small robot on legs: `duck.rs`.
pub mod duck {
    pub const RATE_HZ: f32 = 50.0;
    pub const FRAMES: usize = 5;
    pub const ACTION_RAD: f32 = 0.25;
    pub const MOST: f32 = 4.0;
    /// It steps while asked for more than this share of what it can.
    pub const STILL: f32 = 0.05;
    pub const SPEED_SCALE: f32 = 0.05;

    /// What its network remembers of a moment: the wish ahead, left and turning left, then the switches under its
    /// feet and the sine and cosine of its rhythm.
    #[allow(clippy::too_many_arguments)]
    pub fn row(
        wish: [f32; 3],
        gyro: [f32; 3],
        up: [f32; 3],
        angles: &[f32],
        speeds: &[f32],
        last: &[f32],
        switches: [f32; 2],
        rhythm: [f32; 2],
    ) -> Vec<f32> {
        let mut row = wish.to_vec();
        row.extend(gyro);
        row.extend(up);
        row.extend(angles);
        row.extend(speeds.iter().map(|s| SPEED_SCALE * s));
        row.extend(last);
        row.extend(switches);
        row.extend(rhythm);
        row
    }
}

#[cfg(feature = "python")]
/// `SimConfig.CONTRACT`.
pub fn table(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    use humanoid as h;
    let humanoid = PyDict::new(py);
    for (key, value) in [
        ("rate_hz", h::RATE_HZ),
        ("turning_mps", h::TURNING_MPS),
        ("action_rad", h::ACTION_RAD),
        ("getup_rad", h::GETUP_RAD),
        ("most", h::MOST),
        ("getup_most", h::GETUP_MOST),
        ("gyro_scale", h::GYRO_SCALE),
        ("speed_scale", h::SPEED_SCALE),
        ("pilot_hz", h::PILOT_HZ),
        ("course_far_m", h::COURSE_FAR_M),
        ("course_ago_s", h::COURSE_AGO_S),
        ("eye_m", h::EYE_M),
        ("tall_m", h::TALL_M),
        ("stairs_ago_s", h::STAIRS_AGO_S),
        ("arm_rad_s", h::ARM_RAD_S),
        ("squeeze_m", h::SQUEEZE_M),
        ("whole_fallen_up", h::WHOLE_FALLEN_UP),
        ("whole_step_rad", h::WHOLE_STEP_RAD),
        ("whole_most", h::WHOLE_MOST),
        ("whole_press_rad", h::WHOLE_PRESS_RAD),
        ("whole_arm_press_rad", h::WHOLE_ARM_PRESS_RAD),
        ("whole_told_m", h::WHOLE_TOLD_M),
    ] {
        humanoid.set_item(key, exact(value)?)?;
    }
    for (key, value) in [
        ("frames", h::FRAMES),
        ("ways", h::WAYS),
        ("kneel_actions", h::KNEEL_ACTIONS),
        ("stance_actions", h::STANCE_ACTIONS),
        ("look_actions", h::LOOK_ACTIONS),
        ("finer", h::FINER),
        ("pilot_frames", h::PILOT_FRAMES),
        ("pilot_rest", h::PILOT_REST),
        ("course_seen", h::COURSE_SEEN),
        ("stairs_pictures", h::STAIRS_PICTURES),
        ("whole_frames", h::FRAMES),
        ("whole_pictures", h::WHOLE_PICTURES),
        ("whole_picture", h::WHOLE_PICTURE),
        ("whole_rest", h::WHOLE_REST),
    ] {
        humanoid.set_item(key, value)?;
    }
    humanoid.set_item("full", exact_all(&h::FULL)?)?;
    humanoid.set_item("legs_full", exact_all(&h::LEGS_FULL)?)?;
    humanoid.set_item("ninja_full", exact_all(&h::NINJA_FULL)?)?;
    humanoid.set_item("floor_m", exact_all(&h::FLOOR_M)?)?;
    humanoid.set_item("holding", exact_all(&h::HOLDING)?)?;
    humanoid.set_item("depth_px", h::DEPTH_PX)?;
    humanoid.set_item("camera_px", h::CAMERA_PX)?;
    let pilot_px = (h::DEPTH_PX.0 / 2, h::DEPTH_PX.1 / 2);
    humanoid.set_item("pilot_px", pilot_px)?;

    let duck = PyDict::new(py);
    for (key, value) in [
        ("rate_hz", duck::RATE_HZ),
        ("action_rad", duck::ACTION_RAD),
        ("most", duck::MOST),
        ("still", duck::STILL),
        ("speed_scale", duck::SPEED_SCALE),
    ] {
        duck.set_item(key, exact(value)?)?;
    }
    duck.set_item("frames", duck::FRAMES)?;

    let out = PyDict::new(py);
    out.set_item("humanoid", humanoid)?;
    out.set_item("duck", duck)?;
    Ok(out)
}

#[cfg(feature = "python")]
/// As written here, not with the digits that `f32` adds.
fn exact(value: f32) -> PyResult<f64> {
    Ok(value.to_string().parse::<f64>()?)
}

#[cfg(feature = "python")]
fn exact_all(values: &[f32]) -> PyResult<Vec<f64>> {
    values.iter().map(|v| exact(*v)).collect()
}

#[cfg(feature = "python")]
/// `SimConfig.observation_row`: the row that a network of the programs here sees, from the parts of a moment.
pub fn observation_row(network: &str, parts: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<f32>> {
    let get = |name: &str| -> PyResult<Vec<f32>> {
        let value = parts.and_then(|p| p.get_item(name).ok().flatten());
        let value = value.ok_or_else(|| PyValueError::new_err(format!("needs `{name}`")))?;
        value.extract()
    };
    let three = |name: &str| -> PyResult<[f32; 3]> {
        get(name)?
            .try_into()
            .map_err(|_| PyValueError::new_err(format!("`{name}` needs three numbers")))
    };
    let two = |name: &str| -> PyResult<[f32; 2]> {
        get(name)?
            .try_into()
            .map_err(|_| PyValueError::new_err(format!("`{name}` needs two numbers")))
    };
    Ok(match network {
        "still" => humanoid::still_row(
            three("up")?,
            three("gyro")?,
            &get("angles")?,
            &get("speeds")?,
            &get("last")?,
        ),
        "walk" => humanoid::walk_row(
            three("wish")?,
            three("gyro")?,
            three("up")?,
            &get("angles")?,
            &get("speeds")?,
            &get("last")?,
        ),
        "whole" => humanoid::whole_row(
            three("thing")?,
            three("place")?,
            three("gyro")?,
            three("up")?,
            &get("angles")?,
            &get("speeds")?,
            &get("told")?,
            &get("last")?,
        ),
        "duck" => duck::row(
            three("wish")?,
            three("gyro")?,
            three("up")?,
            &get("angles")?,
            &get("speeds")?,
            &get("last")?,
            two("switches")?,
            two("rhythm")?,
        ),
        _ => {
            let message = format!("no network `{network}`: still, walk, whole or duck");
            return Err(PyValueError::new_err(message));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::humanoid::*;

    #[test]
    fn a_whole_body_row_has_its_parts_in_order() {
        let (angles, speeds, told, last) = ([0.1; 26], [2.0; 26], [0.3; 26], [9.0; 26]);
        let row = whole_row(
            [0.1, 0.2, 3.0],
            [0.4, 0.5, 6.0],
            [7.0; 3],
            [0.0, 0.0, 1.0],
            &angles,
            &speeds,
            &told,
            &last,
        );
        assert_eq!(row.len(), WHOLE_REST + 4 * 26);
        assert_eq!(row[..9], [0.1, 0.2, 3.0, 0.4, 0.5, 6.0, 7.0, 7.0, 7.0]);
        assert_eq!(row[9..12], [0.0, 0.0, -1.0]);
        assert_eq!((row[12], row[38], row[64]), (0.1, 2.0 * SPEED_SCALE, 0.3));
        assert_eq!(row[90], WHOLE_MOST);
        assert_eq!(whole_inputs(26), 2884);
    }

    #[test]
    fn a_whole_body_row_tells_a_far_place_nearer() {
        let none = [0.0; 26];
        let row = whole_row(
            [3.0, 4.0, 0.5],
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            &none,
            &none,
            &none,
            &none,
        );
        let told = [0.6 * WHOLE_TOLD_M, 0.8 * WHOLE_TOLD_M, 0.5];
        assert!(row[..3].iter().zip(told).all(|(a, b)| (a - b).abs() < 1e-6));
    }

    #[test]
    fn the_middle_of_the_finer_picture_is_as_large_as_the_smaller_one() {
        let width = CAMERA_PX.0 as usize;
        let picture: Vec<f32> = (0..width * CAMERA_PX.1 as usize)
            .map(|i| i as f32)
            .collect();
        let middle = middle(&picture);
        assert_eq!(middle.len(), DEPTH_PIXELS);
        assert_eq!(middle[0], (18 * width + 32) as f32);
        assert_eq!(middle[DEPTH_PIXELS - 1], (35 * width + 63) as f32);
    }
}
