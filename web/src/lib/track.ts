/**
 * An $effect reruns when something it read changes. This reads values that the effect
 * has to react to but does not otherwise use, like the theme behind the CSS colours
 * it paints with.
 */
// eslint-disable-next-line @typescript-eslint/no-unused-vars -- Passing the values in is the read.
export function track(..._values: unknown[]): void {
  // There is nothing left to do once the arguments have been read.
}
