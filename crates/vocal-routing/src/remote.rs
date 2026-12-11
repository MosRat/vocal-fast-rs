use crate::{A1Output, RoutingResult};

/// Calls belong to one dedicated control thread. `refresh` updates the vendor's
/// local cache before reads; the controller verifies asynchronous writes.
pub trait RemoteControl: Send {
    fn edition(&mut self) -> RoutingResult<i32>;
    fn version(&mut self) -> RoutingResult<String>;
    fn start_banana(&mut self) -> RoutingResult<()>;
    fn show_banana(&mut self) -> RoutingResult<()>;
    fn refresh(&mut self) -> RoutingResult<()>;
    fn get_float(&mut self, parameter: &str) -> RoutingResult<f32>;
    fn set_floats(&mut self, parameters: &[(String, f32)]) -> RoutingResult<()>;
    fn a1_device(&mut self) -> RoutingResult<Option<A1Output>>;
    fn a1_device_with_outputs(&mut self, _outputs: &[A1Output]) -> RoutingResult<Option<A1Output>> {
        self.a1_device()
    }
    fn output_devices(&mut self) -> RoutingResult<Vec<A1Output>>;
    fn set_a1_device(&mut self, device: Option<&A1Output>) -> RoutingResult<()>;
    fn levels(&mut self) -> (Option<f32>, Option<f32>);
}
